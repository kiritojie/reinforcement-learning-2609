# Reward Module

## Design Objectives

Member 3 designed the reward functions for the team's `RunningEnv`. The baseline uses changes in the game score as a reference. The other modes use continuous movement and different shaping terms for comparison. All six modes use the environment's raw frames and outcome flags, so the same reward definition works with both observation encoders.

## Baseline Reward

Each action earns the change in reported score, with an additional penalty on failure or a bonus on success. Steps with no score change or outcome have zero reward.

## Improved Reward

Forward movement of the game's horizontal view target earns credit and backward movement incurs a penalty. Increases in normalized head-to-feet height earn posture credit, while decreases incur a penalty. Elapsed simulation time carries a small cost. The posture term measures change between frames, so a steady posture contributes zero.

## Mathematical Formulation

For a transition from frame $t$ to frame $t+1$, let $\Delta z=z_{t+1}-z_t$. The raw-frame fields `score`, `view_target_x`, and `sim_time` supply the score, horizontal position proxy $x$, and simulation time $\tau$ in seconds. The indicators $F$ and $S$ equal 1 when `info["failed"]` and `info["success"]` are true, respectively, and 0 otherwise. A timeout or step-limit truncation alone does not trigger either terminal adjustment.

$$
r_{\mathrm{baseline}} = \Delta\mathrm{score} - 2F + 10S
$$

$$
r_{\mathrm{improved}} = \frac{\Delta x}{400} + 0.2\,\Delta H - 0.01\,\Delta\tau - 2F + 10S
$$

$$
H = \operatorname{clip}\!\left(\frac{(y_{\mathrm{left\ foot}} + y_{\mathrm{right\ foot}})/2 - y_{\mathrm{head}}}{544.625},\, 0,\, 1\right)
$$

The raw frame provides the head at `bodies[10]`, the left foot at `bodies[3]`, and the right foot at `bodies[11]`.

## Continuous Progress Variants

Let $p=\Delta x/400$, $p_+=\max(p,0)$, and $d=(x_{\mathrm{left\ foot}}-x_{\mathrm{right\ foot}})/400$. The gait signal is $g=\min(|\Delta d|/(\Delta\tau\,v_{\mathrm{ref}}),1)$ when $\Delta\tau>0$, and $g=0$ otherwise. The reference speed $v_{\mathrm{ref}}$ is `1.0` in the scaled horizontal coordinates per simulation second.

| Mode | Reward per physics frame | Design rationale |
| --- | --- | --- |
| `gait_v2` | $p+2p_+g-0.01\Delta\tau-2F+10S$ | Give extra credit for forward motion accompanied by changing horizontal foot separation. |
| `gait_v3` | $5[p-0.5p_+(1-g)]-0.01\Delta\tau-2F+10S$ | Scale progress by 5 and reduce the forward credit when the gait signal is low. Both gait variants preserve the signed backward penalty within their respective progress scales. |
| `no_posture` | $p-0.01\Delta\tau-2F+10S$ | Isolate progress and elapsed time in the comparison with the posture term in `improved`. |
| `v3a_f10` | $5p-0.01\Delta\tau-10F+10S$ | Use continuous progress as the main feedback, with signed credit for forward and backward movement, a small time cost, and a fall penalty of 10. This is the reward used by the successful checkpoint. |

`view_target_x` supplies the continuous position proxy in these formulas. The evaluation distance uses the `score` reported by the game. With action repeat, the trainer accumulates the per-frame rewards with discount $\gamma$ across the held action. The evaluation return is the undiscounted sum over the episode.

## Hyperparameters and Rationale

The following values are empirical starting points for experiments.

| Parameter | Value | Role |
| --- | ---: | --- |
| `DISTANCE_SCALE` | `400.0` | Scales horizontal movement in game coordinates. |
| `REFERENCE_HEIGHT` | `544.625` | Sets the head-to-feet separation at which normalized height reaches 1. |
| `POSTURE_WEIGHT` | `0.2` | Sets the contribution of changes in normalized height. |
| `TIME_WEIGHT` | `0.01` | Charges 0.01 reward units per simulation second. |
| `FAILURE_PENALTY` | `2.0` | Fall penalty in the baseline, improved, and gait modes. `no_posture` uses the same value and `v3a_f10` uses `10.0`. |
| `SUCCESS_BONUS` | `10.0` | Success bonus in all six modes. |
| `GAIT_WEIGHT` | `2.0` | Weights the extra positive progress in `gait_v2`. |
| `LEG_MOTION_REF` | `1.0` | Sets the foot-separation speed at which the gait signal saturates. |
| `PROGRESS_WEIGHT` | `5.0` | Multiplies progress in `gait_v3`. `v3a_f10` also uses `5.0`. |
| `GAIT_PENALTY` | `0.5` | Reduces gait-adjusted positive progress before scaling in `gait_v3`. |

## Interface and Usage

All functions use the signature `reward(previous_frame, action, next_frame, info)`. They accept `action` for compatibility with `RunningEnv` and compute reward from the observed transition. `normalized_height(frame)` returns the clipped height in `[0, 1]`. `get_reward_function(mode)` accepts `baseline`, `improved`, `gait_v2`, `gait_v3`, `no_posture`, or `v3a_f10`; `train_dqn.py train --reward` accepts the same modes. An unknown mode raises `ValueError` in the selector.

Run the example from `final-project` in the project's Windows Python environment. `prepare_game()` returns the path to the game's DLL. Choose the state dimension with `get_state_encoder(68)` or `get_state_encoder(80)` and switch rewards by passing the desired mode when constructing each environment.

```python
from environment import RunningEnv
from project_setup import prepare_game
from reward import get_reward_function
from state_encoder import get_state_encoder

dll_path = prepare_game()
state_dim = 68  # Use 80 to select the alternate observation encoder.

for mode in ("baseline", "improved", "v3a_f10"):
    env = RunningEnv(
        dll_path,
        encode_state=get_state_encoder(state_dim),
        reward_fn=get_reward_function(mode),
    )
    try:
        env.check_training_ready()
        observation, info = env.reset()
        observation, reward, terminated, truncated, info = env.step(0)
        print(mode, observation.shape, reward, terminated, truncated)
    finally:
        env.close()
```

## Calculation Check

Consider a frame with $\Delta\mathrm{score}=0.2$, $\Delta x=40$, $\Delta H=0.25$, $\Delta\tau=0.04$, and $|\Delta d|=0.02$. These inputs give $p=0.1$ and $g=0.5$. For `v3a_f10`, the running reward is $5(0.1)-0.01(0.04)=0.4996$. Applying each terminal flag to that same transition gives the following values.

| Mode | Running | Failed | Success |
| --- | ---: | ---: | ---: |
| `baseline` | 0.2 | -1.8 | 10.2 |
| `improved` | 0.1496 | -1.8504 | 10.1496 |
| `gait_v2` | 0.1996 | -1.8004 | 10.1996 |
| `gait_v3` | 0.3746 | -1.6254 | 10.3746 |
| `no_posture` | 0.0996 | -1.9004 | 10.0996 |
| `v3a_f10` | 0.4996 | -9.5004 | 10.4996 |

The calculation tests also exercise backward movement, clipping of the normalized height, gait saturation, zero elapsed time, and truncation with neither terminal reward flag set.

## Validation Results

Earlier baseline and improved checks recorded the following results.

| Check | Result |
| --- | --- |
| Unit tests | 15 of 15 passed. |
| Random-action sampling in the game | 10 episodes, 1,286 frames, and 1,276 transitions. |
| Nonzero rewards in the sampled transitions | Baseline 8.54%, improved 100%. |
| Mean absolute improved reward components | Progress `0.008167`, posture `0.001851`, time `0.000333`. |
| Live Windows integration | All four combinations of 68- and 80-dimensional observations and baseline and improved rewards passed. The runs covered 12 episodes and 1,916 transitions. |
| Agreement checks | Each reward mode produced the same results under both state encodings. Online and offline calculations agreed within recording precision. |

The saved `v3a_f10` checkpoint was replayed through the same game interface and completed the course at 100.6 m in 86.4 simulation seconds. The sampled feedback frequencies and the successful replay describe those runs. Comparing reward modes calls for controlled training runs.

## Delivery Checkpoints

The seven delivered checkpoints use `v3a_f10`. DQN selects checkpoints by greedy evaluation success first and distance second. Each of the seven runs had a successful saved checkpoint and an unsuccessful budget-end evaluation. Earlier runs retain their original reward labels and available parameter snapshots, including prototypes that reused the `improved` label. [Checkpoint verification](success_models.csv) · [Experiment archive](EXPERIMENTS.md)
