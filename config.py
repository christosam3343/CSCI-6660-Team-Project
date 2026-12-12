import os

os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"
# Environment settings
ENV_NAME = "CarRacing-v3"
TRACK_SEED = 42
CONTINUOUS = False
DOMAIN_RANDOMIZE = False

# Discrete actions
ACTION_NAMES = {
    0: "No action",
    1: "Steer right",
    2: "Steer left",
    3: "Accelerate",
    4: "Brake",
}

# Visualization settings
WINDOW_WIDTH = 1920
WINDOW_HEIGHT = 1080

# Adaptive camera settings
AUTO_ZOOM = True
CAMERA_MARGIN = 30

# Simulation timing
SIMULATION_FPS = 50

# Demonstration playback
FPS = 50

# Camera framing
TRACK_PADDING = 18
ZOOM_MULTIPLIER = 1.01

# Visual-only scaling (does NOT change physics)
ROAD_VISUAL_SCALE = 1.10
CAR_VISUAL_SCALE = 1.45

# Finish-line geometry
FINISH_LINE_ROWS = 2
FINISH_LINE_COLUMNS = 8
FINISH_LINE_WIDTH_SCALE = 1.10

# Smaller padding = more zoomed in
TRACK_PADDING = 18

# Extra zoom for a closer overall view
ZOOM_MULTIPLIER = 1.01

# Visual-only scaling (does NOT change physics)
ROAD_VISUAL_SCALE = 1.10
CAR_VISUAL_SCALE = 1.45

# Reinforcement learning state settings
STATE_FEATURE_NAMES = (
    "speed",
    "heading_error",
    "track_offset",
    "upcoming_curvature",
    "boundary_proximity",
)

STATE_SIZE = 5
NUM_ACTIONS = 5

# Feature normalization
SPEED_NORMALIZER = 100.0
CURVATURE_LOOKAHEAD = 5

# Reward configuration
REWARD_SCALE = 0.1
OFF_TRACK_PENALTY = -0.20
VALID_LAP_BONUS = 5.0
CRASH_PENALTY = -10.0
# Maximum distance beyond the physical road edge
MAX_OFF_TRACK_DISTANCE = 5.0

# Episode configuration
MAX_EPISODE_STEPS = 3000

# Evaluation configuration
EVALUATION_EPISODES = 30
EVALUATION_SEED = 456
EVALUATION_EPSILON = 0.0

# Training configuration
TRAINING_STEPS = 1_000_000
TRAINING_SEED = 123

# Exploration configuration
EPSILON_START = 1.0
EPSILON_END = 0.05
EPSILON_DECAY_FRACTION = 0.8

# Initial learning parameters
LEARNING_RATE = 0.1
DISCOUNT_FACTOR = 0.99

# Performance optimization
SKIP_PIXEL_OBSERVATIONS = True
