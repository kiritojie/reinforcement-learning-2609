# General parameters
DISTANCE_SCALE = 400.0
TIME_WEIGHT = 0.01

#improved version parameters
REFERENCE_HEIGHT = 544.625
POSTURE_WEIGHT = 0.2

# progress and d_time calculations
def get_progress_and_dt(previous_frame, next_frame):
    progress = (next_frame["view_target_x"]
                - previous_frame["view_target_x"]) / DISTANCE_SCALE
    dt = next_frame["sim_time"] - previous_frame["sim_time"]
    return progress, dt


# Terminal reward calculation
def apply_terminal_reward(reward, info, failure_penalty, success_bonus):
    if info["failed"]:
        reward -= failure_penalty

    if info["success"]:
        reward += success_bonus

    return reward



# Gait motion calculation
def foot_separation(frame):
    return (
        frame["bodies"][3]["x"]
        - frame["bodies"][11]["x"]
    ) / DISTANCE_SCALE


def get_gait_motion(previous_frame, next_frame, dt):
    motion = abs(
        foot_separation(next_frame)
        - foot_separation(previous_frame)
    ) / dt if dt > 0 else 0.0

    return min(motion / LEG_MOTION_REF, 1.0)


#Baseline reward function
FAILURE_PENALTY = 2.0
SUCCESS_BONUS = 10.0
def baseline_reward(previous_frame, action, next_frame, info):
    reward = next_frame['score'] - previous_frame['score']

    reward = apply_terminal_reward(reward, info, FAILURE_PENALTY, SUCCESS_BONUS)

    return reward


# Improved reward function (Dense + Posture)

def normalized_height(frame):

    head_y = frame["bodies"][10]["y"]
    l_foot_y = frame["bodies"][3]["y"]
    r_foot_y = frame["bodies"][11]["y"]

    height = (l_foot_y + r_foot_y) / 2 - head_y
    return max(0.0, min(1.0, height / REFERENCE_HEIGHT))

def improved_reward(previous_frame, action, next_frame, info):

    progress, dt = get_progress_and_dt(previous_frame, next_frame)    

    posture = POSTURE_WEIGHT * (normalized_height(next_frame) 
        - normalized_height(previous_frame))

    time_penalty = TIME_WEIGHT * dt

    reward = progress + posture - time_penalty

    reward = apply_terminal_reward(reward, info, FAILURE_PENALTY, SUCCESS_BONUS)

    return float(reward)



# No Posture Reward
def no_posture_reward(previous_frame, action, next_frame, info):

    progress, dt = get_progress_and_dt(previous_frame, next_frame)
    
    reward = progress - TIME_WEIGHT * dt

    reward = apply_terminal_reward(reward, info, FAILURE_PENALTY, SUCCESS_BONUS)

    return float(reward)



# gait Reward V2
GAIT_WEIGHT = 2.0
LEG_MOTION_REF = 1.0


def gait_reward_v2(previous_frame, action, next_frame, info):

    progress, dt = get_progress_and_dt(previous_frame, next_frame)

    # Dynamic leg motion
    gait = get_gait_motion(previous_frame, next_frame, dt)

    reward = progress + GAIT_WEIGHT * max(progress, 0) * gait - TIME_WEIGHT * dt

    reward = apply_terminal_reward(reward, info, FAILURE_PENALTY, SUCCESS_BONUS)

    return float(reward)

# gait Reward V3
PROGRESS_WEIGHT = 5.0
GAIT_PENALTY = 0.5


def gait_reward_v3(previous_frame, action, next_frame, info):

    progress, dt = get_progress_and_dt(previous_frame, next_frame)

    gait = get_gait_motion(previous_frame, next_frame, dt)

    reward = PROGRESS_WEIGHT * (
        progress - GAIT_PENALTY * max(progress, 0) * (1 - gait)
    ) - TIME_WEIGHT * dt

    reward = apply_terminal_reward(reward, info, FAILURE_PENALTY, SUCCESS_BONUS)

    return float(reward)




# V3-A-F10 Reward
FINAL_FAILURE_PENALTY = 10.0
FINAL_SUCCESS_BONUS = 10.0
FINAL_PROGRESS_WEIGHT = 5.0
def v3a_f10_reward(previous_frame, action, next_frame, info):

    progress, dt = get_progress_and_dt(previous_frame, next_frame)

    reward = FINAL_PROGRESS_WEIGHT * progress - TIME_WEIGHT * dt

    reward = apply_terminal_reward(reward, info, FINAL_FAILURE_PENALTY, FINAL_SUCCESS_BONUS)

    return float(reward)



# Reward selector
def get_reward_function(mode):

    reward_functions = {
        "baseline": baseline_reward,
        "improved": improved_reward,
        "no_posture": no_posture_reward,
        "gait_v2": gait_reward_v2,
        "gait_v3": gait_reward_v3,
        "v3a_f10": v3a_f10_reward,
    }

    if mode not in reward_functions:
        raise ValueError(f"Unknown reward mode: {mode}")

    return reward_functions[mode]