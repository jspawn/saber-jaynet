// QW4-WP2b: `flashnext_hc8p` at Qwen4-35B-A3B's HC geometry -- 4 streams x 2,048, rank 256 (17 column
// tiles, partial stride 272), the hc8 up group K / 4 = 64. The SAME source as the Flash-Next object
// (flashnext_hc8p.hip, whose geometry block reads FN_GEOM_QW4); the symbol names are the Flash-Next
// object's, the geometry is the object's (saber_kernels::flashnext::hcgeom maps a model's
// (hc_count, hidden, lowrank) to these objects). Built with -ffp-contract=off (the parent's row).
#define FN_GEOM_QW4 1
#include "flashnext_hc8p.hip"

#include "qw4_hc_fitq.h"
