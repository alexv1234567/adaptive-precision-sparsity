"""Experiment settings. Every value here comes from the progress report."""

# Workload (Section IV-A)
MODEL_NAME = "textattack/bert-base-uncased-SST-2"   # public Hugging Face checkpoint
DATASET = "nyu-mll/glue"                             # SST-2 is the "sst2" config
MAX_LEN = 128                                        # 128-token inputs

# Data subsets drawn from the SST-2 training split (Section IV-A)
CALIB_SIZE = 512        # sets INT8 activation ranges
SENS_SIZE = 2000        # used for every layer-ranking / assignment decision
SPLIT_SEED = 0

# Per-layer configuration options (Section IV-B)
OPTIONS = ["fp16", "fp16_24", "int8", "int8_24"]
NON_BASELINE_OPTIONS = ["fp16_24", "int8", "int8_24"]

# Theoretical bytes per ORIGINAL weight (Table II).
# 2:4 = half the values + 2-bit index per kept value (= 1 bit, 0.125 B, per original weight)
BYTES_PER_WEIGHT = {
    "fp32": 4.0,
    "fp16": 2.0,
    "fp16_24": 0.5 * 2 + 0.125,   # 1.125
    "int8": 1.0,
    "int8_24": 0.5 * 1 + 0.125,   # 0.625
}

# INT8 calibration (Section III-B)
CALIB_PERCENTILE = 99.99
CALIB_BINS = 2048

# Stage 3 (Section IV-C)
ACC_TOLERANCE = 0.01                                   # 1 percentage point
EPS_L_SWEEP = [0.002, 0.005, 0.01, 0.02, 0.05, 0.1]    # cross-entropy tolerances, nats/sentence

# Evaluation protocol (Section IV-F)
BATCH_SIZES = [1, 8, 32, 128]
WARMUP_ITERS = 50
TIMED_ITERS = 200
POWER_INTERVAL_MS = 100

# Stage 4 recovery fine-tuning
FT_EPOCHS = 1
FT_LR = 2e-5
FT_BATCH_SIZE = 32
FT_WEIGHT_DECAY = 0.01
FT_WARMUP_FRAC = 0.1
