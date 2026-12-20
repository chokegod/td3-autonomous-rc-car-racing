# TD3 Autonomous RC Car Racing

A **Twin Delayed DDPG (TD3)** agent that learns to drive a simulated RC car around randomly generated, cone-marked race tracks using only engineered sensor features — no images.

> 👥 **Group project.** Built as a team for the *Bonus Point Assignment III – Car Racing Challenge* of the course **Reinforcement Learning and Learning-based Control (RLLBC)** at the Institute for Data Science in Mechanical Engineering (DSME), **RWTH Aachen University**, summer semester 2025.
>
> **Team:** Pranav Khisti · Komal Mahajan · Mandar Kulkarni · Mk-Centurion
>
> 🔒 This repository is a **project showcase**. Because it is a graded course assignment, the source code is kept private — happy to walk through it on request.

<p align="center">
  <img src="assets/td3_track_clip.gif" width="320" alt="The trained TD3 agent racing through a series of curves"/>
  <br><em>The trained agent racing through a sequence of curves (screen recording of an evaluation run).</em>
</p>

---

## 🏁 Results

| Metric | Value |
|---|---|
| Algorithm | TD3 (twin critics, delayed actor updates, target policy smoothing) |
| Episode return of final agent | **≈ 82.4** (600-step episode) |
| Episode outcome | Completes the full episode without leaving the track or crashing |
| Training budget | up to 2 M environment steps |

The agent keeps the car between the blue (left) and yellow (right) cones and modulates throttle and brake through the corners. Training was tracked with Weights & Biases; the best checkpoint by evaluation return was kept as the final agent.

<p align="center">
  <img src="assets/td3_demo.gif" width="420" alt="Bird's-eye render of the final agent with steering, brake and throttle gauges"/>
  <br><em>Bird's-eye render of the final agent with its live steering, brake/throttle and speed readouts.</em>
</p>

---

## 🧠 Approach

### Algorithm — TD3
The course provided a DDPG baseline. We extended it to TD3 (Fujimoto et al., 2018) to fix DDPG's Q-value overestimation:

- **Twin critics** — the TD target uses `min(Q1', Q2')`
- **Delayed policy updates** — the actor and all target networks are updated every 2 critic steps
- **Target policy smoothing** — clipped Gaussian noise (σ = 0.2, clip = 0.5) on the target action
- **Soft target updates** with τ = 0.005
- Separate learning rates for the critics (8e-4) and the actor (5e-4)

### Observation engineering
The raw observation (car state, up to 80 cones, 20 centre-line points) is converted into a rotation-friendly feature vector:

- **Cones** → `[used, distance, sin θ, cos θ, is_left, is_right]` per cone (polar coordinates instead of raw x/y)
- **Centre line** → distance, direction (sin/cos) and the local **track heading** (sin/cos of the tangent between consecutive points), giving the agent a look-ahead of the upcoming curvature
- Irrelevant car-state entries are dropped

### Networks
| Network | Architecture |
|---|---|
| Actor | MLP 128 → 128, ReLU, `tanh` output rescaled to the action bounds (steering, throttle, brake) |
| Critics ×2 | MLP (obs + action) → 128 → 128 → 1 |

### Key hyperparameters
| Parameter | Value |
|---|---|
| γ | 0.99 |
| Batch size | 216 |
| Replay buffer | 2 M transitions |
| Exploration noise | 0.25 |
| Random warm-up | 20 000 steps |
| Evaluation | every 10 000 steps; best model saved |

---

## 🛠️ Tech stack
Python · PyTorch · Gymnasium · Stable-Baselines3 (replay buffer) · Weights & Biases · Pygame / Cairo (rendering)

## 📚 References
- S. Fujimoto, H. van Hoof, D. Meger — [*Addressing Function Approximation Error in Actor-Critic Methods*](https://arxiv.org/abs/1802.09477) (TD3), ICML 2018
- [CleanRL DDPG implementation](https://docs.cleanrl.dev/rl-algorithms/ddpg/) — basis of the course starter code
