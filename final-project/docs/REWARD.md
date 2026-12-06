# Reward Module

## Design Objectives

Member 3 independently designed and implemented both reward functions for the team's `RunningEnv`. The baseline uses changes in the game score as a reference. The improved variant supplies feedback on forward movement, posture changes, and elapsed simulation time. Both use the same failure penalty and success bonus. The implementation uses the environment's raw frames and outcome flags, independent of the observation encoder.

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

## Hyperparameters and Rationale

The following values are empirical starting points for experiments.

| Parameter | Value | Role |
| --- | ---: | --- |
| `DISTANCE_SCALE` | `400.0` | Scales horizontal movement in game coordinates. |
| `REFERENCE_HEIGHT` | `544.625` | Sets the head-to-feet separation at which normalized height reaches 1. |
| `POSTURE_WEIGHT` | `0.2` | Sets the contribution of changes in normalized height. |
| `TIME_WEIGHT` | `0.01` | Charges 0.01 reward units per simulation second. |
| `FAILURE_PENALTY` | `2.0` | Applies the same fall penalty in both modes. |
| `SUCCESS_BONUS` | `10.0` | Applies the same success bonus in both modes. |

## Interface and Usage

`baseline_reward(previous_frame, action, next_frame, info)` and `improved_reward(previous_frame, action, next_frame, info)` take the raw frames before and after an action plus the outcome flags. Both accept `action` for compatibility with `RunningEnv` and compute reward from the observed transition. `normalized_height(frame)` returns the clipped height in `[0, 1]`. `get_reward_function(mode)` takes `"baseline"` or `"improved"` and raises `ValueError` for any other mode.

Run the example from `final-project` in the project's Windows Python environment. `prepare_game()` returns the path to the game's DLL. Choose the state dimension with `get_state_encoder(68)` or `get_state_encoder(80)` and switch rewards by passing the desired mode when constructing each environment.

```python
from environment import RunningEnv
from project_setup import prepare_game
from reward import get_reward_function
from state_encoder import get_state_encoder

dll_path = prepare_game()
state_dim = 68  # Use 80 to select the alternate observation encoder.

for mode in ("baseline", "improved"):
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

## Validation Results

| Check | Result |
| --- | --- |
| Unit tests | 15 of 15 passed. |
| Random-action sampling in the game | 10 episodes, 1,286 frames, and 1,276 transitions. |
| Nonzero rewards in the sampled transitions | Baseline 8.54%, improved 100%. |
| Mean absolute improved reward components | Progress `0.008167`, posture `0.001851`, time `0.000333`. |
| Live Windows integration | All four combinations of 68- and 80-dimensional observations and baseline and improved rewards passed. The runs covered 12 episodes and 1,916 transitions. |
| Agreement checks | Each reward mode produced the same results under both state encodings. Online and offline calculations agreed within recording precision. |

## Limitations

The results establish reward behavior on the sampled transitions and compatibility with `RunningEnv`. DQN learning performance and live episodes that successfully complete the course remain unverified. The higher share of nonzero rewards measures feedback frequency. Both modes still require a controlled training comparison to evaluate learning performance.
