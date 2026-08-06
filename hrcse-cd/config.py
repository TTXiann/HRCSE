# =============================================================================
# Model structure hyper-parameters (hardcoded; training and test must match)
#
# Corresponding original CLI arguments:
#   --ft --rank 2 --updater_type gate --norm_type rms_share --enc_type ddsc
#   --n_enc 4 --num_classes 1
#
# Notes:
#   - The rest of the structure (gate updater / rms_share normalization /
#     DDSC_K encoder unit / Stem at 1/8 resolution / binary sigmoid head)
#     is fixed in model/decoder.py and not exposed as switches here.
#   - Changing the constants below requires retraining; testing must load
#     weights trained with the same structure.
# =============================================================================

MODEL_VERSION = 'small'   # DINOv3 backbone version: small / base
N_ENC = 4                 # Number of multi-scale encoder output layers (decoder depth)
FT = True                 # True: freeze backbone + insert trainable adapters
RANK = 2                  # Rank of the DDSC_K dynamic convolution kernel
