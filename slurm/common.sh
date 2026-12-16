# Sourced by every job. Set these before sbatch, or edit the defaults.
export DATA_ROOT=${DATA_ROOT:-/path/to/data}              # holds babel/ (LDC release) and babel_rttm/ (references)
export OUT_ROOT=${OUT_ROOT:-/path/to/output}              # training data, adapters, model outputs
export CAPSTONE_ROOT=${CAPSTONE_ROOT:-/path/to/capstone}  # team repository (fold manifests, scorer)
export VIBEVOICE_ROOT=${VIBEVOICE_ROOT:-/path/to/VibeVoice}
export HF_HOME=${HF_HOME:-$OUT_ROOT/hf_cache}
[ -n "${ENV_SETUP:-}" ] && source "$ENV_SETUP"            # script that activates the Python environment

# The 5 languages of group G1 come first, then the other 20.
CORPORA=(IARPA_BABEL_BP_104 IARPA_BABEL_BP_107 IARPA_BABEL_OP2_202 IARPA_BABEL_OP1_204 IARPA_BABEL_OP3_404
  IARPA_BABEL_BP_101 IARPA_BABEL_BP_105 IARPA_BABEL_BP_106 IARPA_BABEL_OP1_102 IARPA_BABEL_OP1_103
  IARPA_BABEL_OP1_201 IARPA_BABEL_OP1_206 IARPA_Babel_203 IARPA_BABEL_OP2_205 IARPA_BABEL_OP2_207
  IARPA_BABEL_OP2_301 IARPA_BABEL_OP2_302 IARPA_BABEL_OP2_303 IARPA_BABEL_OP2_304 IARPA_BABEL_OP3_305
  IARPA_BABEL_OP3_306 IARPA_BABEL_OP3_307 IARPA_BABEL_OP3_401 IARPA_BABEL_OP3_402 IARPA_BABEL_OP3_403)
