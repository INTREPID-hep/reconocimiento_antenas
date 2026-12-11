// HLS wrapper of the 64 -> 32 -> 5 head (hls4ml) to go INSIDE the DPU bitstream.
//
// Interface: AXI-lite ONLY (a single "control" bundle, same pattern as any HLS IP):
//   in[14]  : 14 32-bit words = 448 bits = 64 values of 7 bits (value*16, 0..96). Value k goes in bits
//             [7k, 7k+6]. It is EXACTLY the packing of head_pynq.py (pack() function).
//   out[5]  : 5 logits, ap_fixed<24,14> in the low 24 bits, already sign-extended to 32 bits (int32).
//             To get the logit:  out[k] / 1024.0   (10 decimals)
// Control: the usual ap_ctrl_hs (register 0x00: bit0 ap_start, bit1 ap_done, bit2 ap_idle).
//
// NOTE: the names input_t, result_t, N_INPUT_1_1 and N_LAYER_4 are the ones hls4ml 0.8.1 generates in
// firmware/defines.h; if in your project they are named differently, change them here.
#include "ap_int.h"
#include "ap_fixed.h"
#include "antena_head.h"

extern "C" {
void antena_head_krnl(ap_uint<32> in[14], ap_int<32> out[5]) {
#pragma HLS INTERFACE s_axilite port = in     bundle = control
#pragma HLS INTERFACE s_axilite port = out    bundle = control
#pragma HLS INTERFACE s_axilite port = return bundle = control

        // 14 x 32 bits -> 448 bits
    ap_uint<448> bits;
    for (int j = 0; j < 14; j++) {
#pragma HLS UNROLL
        bits.range(32 * j + 31, 32 * j) = in[j];
    }

        // 448 bits -> 64 ap_ufixed<7,3> values (the 7 bits are copied as they are, without conversion)
    input_t x[N_INPUT_1_1];
    for (int k = 0; k < N_INPUT_1_1; k++) {
#pragma HLS UNROLL
        x[k].range(6, 0) = bits.range(7 * k + 6, 7 * k);
    }

    result_t y[N_LAYER_4];
    antena_head(x, y);

        // 5 24-bit logits -> signed int32
    for (int k = 0; k < N_LAYER_4; k++) {
#pragma HLS UNROLL
        ap_int<24> r;
        r.range(23, 0) = y[k].range(23, 0);
        out[k] = r;
    }
}
}
