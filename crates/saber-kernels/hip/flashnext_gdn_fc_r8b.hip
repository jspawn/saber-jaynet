// I8-TRUNK-B6 (`--fn-i8r-rot had128`): family 5's had_128 twin in its OWN object (so `flashnext_gdn_fc` keeps its
// bytes; -ffp-contract=off by kbuild's `flashnext_gdn` prefix, as its parent): the fused update + the norm's
// bf16 rows, and each head row's half wave writes that head's had_128-rotated int8 codes + its 1 x 128 scale
// (sgdn_rec.h NQ8 4, i8r::rot8_b128) -- no arrival counter, no last arriver (i8ctr is taken and unused, so the
// argument list is `fn86i_gdn_fused_update_nr8_fc_f16s_w4k128v128_ab1`'s).
#define SGDN_OPT_F16_STREAM 1
#include "sgdn_rec.h"

#define GDN_KIND sgdn::kStateF16
#define GDN_CARRY true
#define GDN_NAME(prefix, suffix) prefix##_f16s_##suffix
#include "flashnext_gdn_fc_r8b.inc"
#undef GDN_NAME
#undef GDN_CARRY
#undef GDN_KIND

#define GDN_KIND sgdn::kStateF32
#define GDN_CARRY false
#define GDN_NAME(prefix, suffix) prefix##_f32s_##suffix
#include "flashnext_gdn_fc_r8b.inc"
#undef GDN_NAME
#undef GDN_CARRY
#undef GDN_KIND
