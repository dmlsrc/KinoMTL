// BT.2100 HLG from linear light, and 10-bit 4:2:0 Y'CbCr as x420
// (kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange) stores it, for Metal sources only.
//
// HLG. Linear light is display-referred, 1.0 at the HDR reference white of 203 cd/m2 (BT.2408).
// Negative light is clipped before and after the matrix to BT.2020. BT.2100's HLG inverse OOTF for
// its reference display, L_W 1000 cd/m2, L_B 0 and system gamma 1.2, scales the three components
// by one factor from the display luminance:
//
//   Y_D = 0.2627 R_D + 0.6780 G_D + 0.0593 B_D
//   E = (Y_D / L_W)^((1 - gamma) / gamma) F_D / L_W        (E = 0 where Y_D = 0)
//
// and the OETF takes each component of E, clipped to its domain [0, 1], to E':
//
//   E' = sqrt(3 E) up to 1 / 12, a ln(12 E - b) + c above
//   a = 0.17883277, b = 1 - 4 a, c = 0.5 - a ln(4 a)
//
// Reference white lands on E' = 0.7499, BT.2408's 75%, and the reference display's peak, 1000
// cd/m2 or linear 4.926 on a neutral, on 1.0, above which each component clips. The luminance is
// floored at 1e-30, so that black is not 0 times infinity, nor a luminance flushed to zero inside
// pow: where the floor applies, every component is below 2e-29 and E below 2e-24 with it or
// without, so it changes no code.
//
// x420. Y' = Kr R' + (1 - Kr - Kb) G' + Kb B', Cb = (B' - Y') / (2 (1 - Kb)) and
// Cr = (R' - Y') / (2 (1 - Kr)), video range: Y = 64 + 876 Y', Cb and Cr codes 512 + 896 C, each
// rounded to the nearest code and stored in the top 10 bits of 16. Chroma is sited left, HEVC's
// default: co-sited with the even columns, filtered [1, 2, 1] / 4 over columns 2i - 1, 2i and
// 2i + 1 (column 0 standing in for the one left of it), and between rows 2j and 2j + 1, their mean.
// The filter runs on R'G'B', which is the same as on Cb and Cr, since they are linear in it. Width
// and height are even.
#pragma once

#include <metal_stdlib>

// The HLG R'G'B' of nonnegative BT.2020 linear light.
inline float3 hlg_from_bt2020(float3 linear) {
    const float3 display = linear * 0.203f;  // F_D / L_W: 203 / 1000 cd/m2
    const float luminance = metal::dot(display, float3(0.2627f, 0.6780f, 0.0593f));  // Y_D / L_W
    const float3 e =
        metal::clamp(display * metal::pow(metal::max(luminance, 1e-30f), -1.0f / 6.0f), 0.0f, 1.0f);
    const float3 logarithmic =
        0.17883277f * metal::log(12.0f * e - 0.28466892f) + 0.559910729529562f;
    return metal::select(logarithmic, metal::sqrt(3.0f * e), e <= 1.0f / 12.0f);
}

// The HLG R'G'B' of linear light in other primaries: negative source light clipped, `to_bt2020`
// applied, and negative BT.2020 light clipped.
inline float3 hlg_from_source(float3 source, metal::float3x3 to_bt2020) {
    return hlg_from_bt2020(metal::max(to_bt2020 * metal::max(source, 0.0f), 0.0f));
}

// A Y'CbCr matrix: the luma weights (Kr, 1 - Kr - Kb, Kb) and the chroma scales.
struct YCbCrMatrix {
    float3 luma;
    float cb_scale;  // 1 / (2 (1 - Kb))
    float cr_scale;  // 1 / (2 (1 - Kr))
};

// ITU-R BT.709's, Kr 0.2126 and Kb 0.0722.
constant YCbCrMatrix kBt709YCbCr = {float3(0.2126f, 0.7152f, 0.0722f), 1.0f / 1.8556f,
                                    1.0f / 1.5748f};
// ITU-R BT.2020's non-constant-luminance one, which BT.2100 keeps for HLG: Kr 0.2627, Kb 0.0593.
constant YCbCrMatrix kBt2020YCbCr = {float3(0.2627f, 0.6780f, 0.0593f), 1.0f / 1.8814f,
                                     1.0f / 1.4746f};

// A 10-bit code in the top 10 bits of 16.
inline ushort x420_code(float value) {
    return ushort(ushort(metal::clamp(metal::rint(value), 0.0f, 1023.0f)) << 6);
}

// One 2x2 block of x420: its four luma codes and its chroma pair.
struct X420Block {
    ushort4 luma;    // (x, y), (x + 1, y), (x, y + 1), (x + 1, y + 1)
    ushort2 chroma;  // Cb, Cr
};

// The block at even column x and row y from R'G'B' at columns x - 1, x and x + 1 of rows y
// (left0, here0, right0) and y + 1 (left1, here1, right1); at x = 0, column 0 is passed as its own
// left neighbor.
inline X420Block x420_block(float3 left0, float3 here0, float3 right0, float3 left1, float3 here1,
                            float3 right1, YCbCrMatrix matrix) {
    X420Block block;
    block.luma = ushort4(x420_code(64.0f + 876.0f * metal::dot(here0, matrix.luma)),
                         x420_code(64.0f + 876.0f * metal::dot(right0, matrix.luma)),
                         x420_code(64.0f + 876.0f * metal::dot(here1, matrix.luma)),
                         x420_code(64.0f + 876.0f * metal::dot(right1, matrix.luma)));
    // [1, 2, 1] / 4 within each row, then the two rows' mean.
    const float3 m = ((left0 + 2.0f * here0 + right0) + (left1 + 2.0f * here1 + right1)) * 0.125f;
    const float m_luma = metal::dot(m, matrix.luma);
    block.chroma = ushort2(x420_code(512.0f + 896.0f * (m.b - m_luma) * matrix.cb_scale),
                           x420_code(512.0f + 896.0f * (m.r - m_luma) * matrix.cr_scale));
    return block;
}
