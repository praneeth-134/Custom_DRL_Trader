"""
actor_critic_agent.py
---------------------
TD3-style actor-critic in TensorFlow/Keras:
  * actor  : Dense 128-128-64 + LayerNorm, tanh output
  * twin critics (clipped double-Q) + target networks with soft (Polyak) updates
  * target-policy smoothing and delayed actor updates
  * experience replay

Fixes vs. the original version:
  1. warm_up (5000) was larger than the number of transitions ever collected
     (~4860 saved in the metadata), so the networks were NEVER updated - the
     "trained" model was just random initial weights.
  2. Only 10 gradient updates per episode. Now 1 update per environment step.
  3. Delayed actor update keyed on `len(buffer) % 2`, which is constant once the
     buffer is full (actor then updates always or never). Now a step counter.
  4. Stored `done = terminated or truncated`, so running out of data was treated
     as a terminal state. Now only true terminations stop bootstrapping.
  5. Target-network update via get_weights()/set_weights() numpy round-trips
     (very slow: ~8 s/episode). Now tf.Variable.assign inside tf.function.
  6. Normaliser fit on 100 reset states, where position/balance were constant
     (std ~ 1e-8). Features are now scaled in the data pipeline instead.
  7. Exploration noise barely decayed (0.999 per episode). Now linear decay.
"""

from __future__ import annotations

import json
import os

import numpy as np
import tensorflow as tf
from tqdm import trange


class ReplayBuffer:
    """Fixed-size numpy ring buffer (much faster than deque + np.stack)."""

    def __init__(self, capacity, state_dim, action_dim):
        self.capacity = int(capacity)
        self.s = np.zeros((self.capacity, state_dim), np.float32)
        self.a = np.zeros((self.capacity, action_dim), np.float32)
        self.r = np.zeros((self.capacity, 1), np.float32)
        self.s2 = np.zeros((self.capacity, state_dim), np.float32)
        self.d = np.zeros((self.capacity, 1), np.float32)
        self.ptr, self.size = 0, 0

    def push(self, s, a, r, s2, terminated):
        i = self.ptr
        self.s[i], self.a[i], self.r[i], self.s2[i], self.d[i] = s, a, r, s2, float(terminated)
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size, rng):
        idx = rng.integers(0, self.size, size=batch_size)
        return self.s[idx], self.a[idx], self.r[idx], self.s2[idx], self.d[idx]

    def __len__(self):
        return self.size


class ActorCriticAgent:
    def __init__(
        self,
        env,
        gamma=0.95,
        tau=0.005,
        actor_lr=1e-4,
        critic_lr=3e-4,
        buffer_size=200_000,
        batch_size=256,
        warm_up=2_000,
        policy_delay=2,
        expl_noise=0.3,
        expl_noise_final=0.05,
        target_noise=0.2,
        noise_clip=0.5,
        weight_decay=0.0,
        seed=42,
    ):
        self.env = env
        self.state_size = env.observation_space.shape[0]
        self.action_size = env.action_space.shape[0]
        self.gamma, self.tau = gamma, tau
        self.batch_size, self.warm_up = batch_size, warm_up
        self.policy_delay = policy_delay
        self.expl_noise_start = expl_noise
        self.expl_noise_final = expl_noise_final
        self.expl_noise = expl_noise
        self.target_noise, self.noise_clip = target_noise, noise_clip
        self.config = dict(gamma=gamma, tau=tau, actor_lr=actor_lr, critic_lr=critic_lr,
                           buffer_size=buffer_size, batch_size=batch_size, warm_up=warm_up,
                           policy_delay=policy_delay, expl_noise=expl_noise,
                           expl_noise_final=expl_noise_final, target_noise=target_noise,
                           noise_clip=noise_clip, weight_decay=weight_decay, seed=seed)

        self.rng = np.random.default_rng(seed)
        tf.random.set_seed(seed)

        self.actor = self._build_actor()
        self.critic1 = self._build_critic()
        self.critic2 = self._build_critic()
        self.target_actor = self._build_actor()
        self.target_critic1 = self._build_critic()
        self.target_critic2 = self._build_critic()
        self.target_actor.set_weights(self.actor.get_weights())
        self.target_critic1.set_weights(self.critic1.get_weights())
        self.target_critic2.set_weights(self.critic2.get_weights())

        # AdamW (decoupled weight decay) = L2-style regularisation against overfitting
        def opt(lr, **kw):
            if weight_decay > 0:
                return tf.keras.optimizers.AdamW(lr, weight_decay=weight_decay, **kw)
            return tf.keras.optimizers.Adam(lr, **kw)
        self.actor_optimizer = opt(actor_lr)
        self.critic1_optimizer = opt(critic_lr, clipnorm=1.0)
        self.critic2_optimizer = opt(critic_lr, clipnorm=1.0)

        self.replay_buffer = ReplayBuffer(buffer_size, self.state_size, self.action_size)
        self.total_updates = 0

    # -- networks -------------------------------------------------------------
    def _build_actor(self):
        x = inp = tf.keras.Input(shape=(self.state_size,))
        for units in [128, 128, 64]:
            x = tf.keras.layers.Dense(units, activation="relu")(x)
            x = tf.keras.layers.LayerNormalization()(x)
        # small final init -> initial actions near 0 (balanced portfolio)
        out = tf.keras.layers.Dense(
            self.action_size, activation="tanh",
            kernel_initializer=tf.keras.initializers.RandomUniform(-3e-3, 3e-3))(x)
        return tf.keras.Model(inp, out)

    def _build_critic(self):
        s = tf.keras.Input(shape=(self.state_size,))
        a = tf.keras.Input(shape=(self.action_size,))
        sh = tf.keras.layers.Dense(256, activation="relu")(s)
        ah = tf.keras.layers.Dense(256, activation="relu")(a)
        x = tf.keras.layers.Concatenate()([sh, ah])
        for units in [128, 64]:
            x = tf.keras.layers.Dense(units, activation="relu")(x)
            x = tf.keras.layers.LayerNormalization()(x)
        out = tf.keras.layers.Dense(1)(x)
        return tf.keras.Model([s, a], out)

    # -- acting -----------------------------------------------------------------
    def act(self, state, add_noise=True):
        action = self._policy(tf.convert_to_tensor(state[None, :], tf.float32)).numpy()[0]
        if add_noise:
            action = action + self.rng.normal(0.0, self.expl_noise, size=self.action_size)
        return np.clip(action, -1.0, 1.0).astype(np.float32)

    @tf.function
    def _policy(self, s):
        return self.actor(s, training=False)

    def remember(self, s, a, r, s2, terminated):
        self.replay_buffer.push(s, a, r, s2, terminated)

    # -- learning -----------------------------------------------------------------
    @tf.function
    def _train_critics(self, s, a, r, s2, d):
        a2 = self.target_actor(s2, training=False)
        noise = tf.clip_by_value(tf.random.normal(tf.shape(a2), 0.0, self.target_noise),
                                 -self.noise_clip, self.noise_clip)
        a2 = tf.clip_by_value(a2 + noise, -1.0, 1.0)
        q_next = tf.minimum(self.target_critic1([s2, a2], training=False),
                            self.target_critic2([s2, a2], training=False))
        y = tf.stop_gradient(r + self.gamma * (1.0 - d) * q_next)

        with tf.GradientTape(persistent=True) as tape:
            l1 = tf.reduce_mean(tf.square(y - self.critic1([s, a], training=True)))
            l2 = tf.reduce_mean(tf.square(y - self.critic2([s, a], training=True)))
        self.critic1_optimizer.apply_gradients(
            zip(tape.gradient(l1, self.critic1.trainable_variables), self.critic1.trainable_variables))
        self.critic2_optimizer.apply_gradients(
            zip(tape.gradient(l2, self.critic2.trainable_variables), self.critic2.trainable_variables))
        del tape
        return l1 + l2

    @tf.function
    def _train_actor_and_targets(self, s):
        with tf.GradientTape() as tape:
            loss = -tf.reduce_mean(self.critic1([s, self.actor(s, training=True)], training=False))
        self.actor_optimizer.apply_gradients(
            zip(tape.gradient(loss, self.actor.trainable_variables), self.actor.trainable_variables))
        for net, tgt in ((self.actor, self.target_actor),
                         (self.critic1, self.target_critic1),
                         (self.critic2, self.target_critic2)):
            for w, tw in zip(net.weights, tgt.weights):
                tw.assign(self.tau * w + (1.0 - self.tau) * tw)
        return loss

    def replay(self):
        if len(self.replay_buffer) < max(self.batch_size, self.warm_up):
            return None, None
        s, a, r, s2, d = self.replay_buffer.sample(self.batch_size, self.rng)
        critic_loss = self._train_critics(s, a, r, s2, d)
        actor_loss = None
        self.total_updates += 1
        if self.total_updates % self.policy_delay == 0:
            actor_loss = self._train_actor_and_targets(s)
        return float(critic_loss), None if actor_loss is None else float(actor_loss)

    # -- evaluation ---------------------------------------------------------------
    def run_episode(self, env, add_noise=False):
        """Deterministic pass over an env; returns net-worth curve and step infos."""
        s, _ = env.reset()
        infos, done = [], False
        while not done:
            a = self.act(s, add_noise=add_noise)
            s, r, term, trunc, info = env.step(a)
            info = dict(info, reward=r, action=a)
            infos.append(info)
            done = term or trunc
        return env.net_worths, infos

    # -- training loop --------------------------------------------------------------
    def train(self, episodes=100, val_env=None, eval_every=5, print_every=5,
              checkpoint_dir=None, metric_fn=None, select_after=None):
        """
        Train on self.env. If val_env is given, evaluate deterministically every
        `eval_every` episodes and keep the weights with the best validation score
        (early-stopping style model selection - prevents keeping an overfit policy).
        Selection only starts after `select_after` episodes (default: 25% of
        training), otherwise the untrained 'hold everything 50/50' policy can win.
        Returns (final_net_worths, returns_pct, history).
        """
        net_worths, returns, history = [], [], []
        best_score, best_weights = -np.inf, None
        select_after = episodes // 4 if select_after is None else select_after
        loop = trange(episodes, desc="Training")
        for ep in loop:
            frac = ep / max(1, episodes - 1)
            self.expl_noise = self.expl_noise_start + frac * (self.expl_noise_final - self.expl_noise_start)

            s, _ = self.env.reset()
            done, total_r, steps, c_losses = False, 0.0, 0, []
            info = {}
            while not done:
                a = self.act(s, add_noise=True)
                s2, r, term, trunc, info = self.env.step(a)
                self.remember(s, a, r, s2, term)        # store TERMINATED, not done
                cl, _ = self.replay()
                if cl is not None:
                    c_losses.append(cl)
                s, total_r, steps = s2, total_r + r, steps + 1
                done = term or trunc

            nw = info.get("net_worth", self.env.initial_balance)
            pct = (nw / self.env.initial_balance - 1) * 100
            net_worths.append(nw)
            returns.append(pct)
            rec = {"episode": ep + 1, "final_net_worth": nw, "portfolio_return_pct": pct,
                   "steps": steps, "critic_loss": float(np.mean(c_losses)) if c_losses else np.nan,
                   "expl_noise": self.expl_noise}

            if val_env is not None and (ep + 1) % eval_every == 0 and len(self.replay_buffer) >= self.warm_up:
                curve, _ = self.run_episode(val_env)
                score = metric_fn(curve) if metric_fn else curve[-1]
                rec["val_score"] = score
                rec["val_return_pct"] = (curve[-1] / curve[0] - 1) * 100
                if ep + 1 >= select_after and score > best_score:
                    best_score = score
                    best_weights = [m.get_weights() for m in self._models()]
                    if checkpoint_dir:
                        self.save(checkpoint_dir)
            history.append(rec)

            if (ep + 1) % print_every == 0:
                post = {"Ret": f"{pct:.2f}%", "Net": f"${nw:,.0f}", "noise": f"{self.expl_noise:.2f}"}
                if "val_return_pct" in rec:
                    post["Val"] = f"{rec['val_return_pct']:.2f}%"
                loop.set_postfix(post)

        if best_weights is not None:
            for m, w in zip(self._models(), best_weights):
                m.set_weights(w)
            print(f"Restored best weights (validation score = {best_score:.4f})")
        return net_worths, returns, history

    # -- persistence ------------------------------------------------------------------
    def _models(self):
        return [self.actor, self.critic1, self.critic2,
                self.target_actor, self.target_critic1, self.target_critic2]

    _NAMES = ["actor", "critic1", "critic2", "target_actor", "target_critic1", "target_critic2"]

    def save(self, directory):
        os.makedirs(directory, exist_ok=True)
        for name, m in zip(self._NAMES, self._models()):
            m.save_weights(os.path.join(directory, f"{name}.weights.h5"))
        meta = dict(self.config, state_size=self.state_size, action_size=self.action_size,
                    transitions_collected=len(self.replay_buffer),
                    gradient_updates=self.total_updates)
        with open(os.path.join(directory, "agent_config.json"), "w") as f:
            json.dump(meta, f, indent=2)

    def load(self, directory):
        for name, m in zip(self._NAMES, self._models()):
            m.load_weights(os.path.join(directory, f"{name}.weights.h5"))
