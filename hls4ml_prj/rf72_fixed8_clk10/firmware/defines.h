#ifndef DEFINES_H_
#define DEFINES_H_

#include "ap_fixed.h"
#include "ap_int.h"
#include "nnet_utils/nnet_types.h"
#include <array>
#include <cstddef>
#include <cstdio>
#include <tuple>
#include <tuple>


// hls-fpga-machine-learning insert numbers

// hls-fpga-machine-learning insert layer-precision
typedef nnet::array<ap_fixed<8,2,AP_RND,AP_SAT,0>, 1*1> input_t;
typedef ap_fixed<18,8,AP_RND,AP_SAT,0> conv1_accum_t;
typedef nnet::array<ap_fixed<8,5,AP_RND,AP_SAT,0>, 8*1> layer2_t;
typedef ap_fixed<8,2,AP_RND,AP_SAT,0> conv1_weight_t;
typedef ap_fixed<8,2,AP_RND,AP_SAT,0> conv1_bias_t;
typedef nnet::array<ap_fixed<8,5,AP_RND,AP_SAT,0>, 8*1> layer3_t;
typedef ap_fixed<18,8> relu1_table_t;
typedef ap_fixed<18,8,AP_RND,AP_SAT,0> pool1_accum_t;
typedef nnet::array<ap_fixed<8,5,AP_RND,AP_SAT,0>, 8*1> layer4_t;
typedef ap_fixed<18,8,AP_RND,AP_SAT,0> conv2_accum_t;
typedef nnet::array<ap_fixed<8,5,AP_RND,AP_SAT,0>, 12*1> layer5_t;
typedef ap_fixed<8,2,AP_RND,AP_SAT,0> conv2_weight_t;
typedef ap_fixed<8,2,AP_RND,AP_SAT,0> conv2_bias_t;
typedef nnet::array<ap_fixed<8,5,AP_RND,AP_SAT,0>, 12*1> layer6_t;
typedef ap_fixed<18,8> relu2_table_t;
typedef ap_fixed<18,8,AP_RND,AP_SAT,0> pool2_accum_t;
typedef nnet::array<ap_fixed<8,5,AP_RND,AP_SAT,0>, 12*1> layer7_t;
typedef ap_fixed<18,8,AP_RND,AP_SAT,0> conv3_accum_t;
typedef nnet::array<ap_fixed<8,5,AP_RND,AP_SAT,0>, 16*1> layer8_t;
typedef ap_fixed<8,2,AP_RND,AP_SAT,0> conv3_weight_t;
typedef ap_fixed<8,2,AP_RND,AP_SAT,0> conv3_bias_t;
typedef nnet::array<ap_fixed<8,5,AP_RND,AP_SAT,0>, 16*1> layer9_t;
typedef ap_fixed<18,8> relu3_table_t;
typedef ap_fixed<18,8,AP_RND,AP_SAT,0> fc1_accum_t;
typedef nnet::array<ap_fixed<8,5,AP_RND,AP_SAT,0>, 24*1> layer11_t;
typedef ap_fixed<8,2,AP_RND,AP_SAT,0> fc1_weight_t;
typedef ap_fixed<8,2,AP_RND,AP_SAT,0> fc1_bias_t;
typedef ap_uint<1> layer11_index;
typedef nnet::array<ap_fixed<8,5,AP_RND,AP_SAT,0>, 24*1> layer12_t;
typedef ap_fixed<18,8> relu4_table_t;
typedef ap_fixed<18,8,AP_RND,AP_SAT,0> fc_out_accum_t;
typedef nnet::array<ap_fixed<8,6,AP_RND,AP_SAT,0>, 10*1> layer13_t;
typedef ap_fixed<8,2,AP_RND,AP_SAT,0> fc_out_weight_t;
typedef ap_fixed<8,2,AP_RND,AP_SAT,0> fc_out_bias_t;
typedef ap_uint<1> layer13_index;
typedef ap_ufixed<20,5> softmax_accum_t;
typedef nnet::array<ap_fixed<16,6>, 10*1> result_t;
typedef ap_fixed<18,8> softmax_table_t;
typedef ap_ufixed<16,1,AP_RND_CONV,AP_SAT,0> softmax_exp_table_t;
typedef ap_ufixed<16,1,AP_RND_CONV,AP_SAT,0> softmax_inv_table_t;
typedef ap_ufixed<20,5> softmax_inv_inp_t;
typedef ap_ufixed<6,4,AP_TRN,AP_SAT,0> softmax_inp_norm_t;

// hls-fpga-machine-learning insert emulator-defines


#endif
