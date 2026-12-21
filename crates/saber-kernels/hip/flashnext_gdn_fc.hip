// Saber gated-delta-net kernels, CLEANROOM-2 (CR2-3c): Flash-Next's width-1 verify class (spec 2.4.4, 2.6.2) --
// the f16-carry recurrent / fused updates (each row's state rounded through f16 before the next, so a w-row
// window equals w single-token steps), and the same with the gated norm + fp8 quant tail after each (sequence,
// head) (FN86, `_rc` = the reciprocal-scale arm). Bodies in sgdn_rec.h; this file names the symbols.
#define SGDN_OPT_F16_STREAM 1
#include "sgdn_rec.h"

#define GDN_KIND sgdn::kStateF16
#define GDN_CARRY true
#define GDN_NAME(prefix, suffix) prefix##_f16s_##suffix
#include "flashnext_gdn_fc.inc"
#undef GDN_NAME
#undef GDN_CARRY
#undef GDN_KIND

#define GDN_KIND sgdn::kStateF32
#define GDN_CARRY false
#define GDN_NAME(prefix, suffix) prefix##_f32s_##suffix
#include "flashnext_gdn_fc.inc"
#undef GDN_NAME
#undef GDN_CARRY
#undef GDN_KIND
