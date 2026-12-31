#include <iostream>

#include "myproject.h"
#include "parameters.h"


void myproject(
    hls::stream<input_t> &input_image,
    hls::stream<result_t> &layer14_out
) {

    // hls-fpga-machine-learning insert IO
    #pragma HLS INTERFACE axis port=input_image,layer14_out 
    #pragma HLS DATAFLOW

    // hls-fpga-machine-learning insert load weights
#ifndef __SYNTHESIS__
    static bool loaded_weights = false;
    if (!loaded_weights) {
        nnet::load_weights_from_txt<conv1_weight_t, 72>(w2, "w2.txt");
        nnet::load_weights_from_txt<conv1_bias_t, 8>(b2, "b2.txt");
        nnet::load_weights_from_txt<conv2_weight_t, 864>(w5, "w5.txt");
        nnet::load_weights_from_txt<conv2_bias_t, 12>(b5, "b5.txt");
        nnet::load_weights_from_txt<conv3_weight_t, 1728>(w8, "w8.txt");
        nnet::load_weights_from_txt<conv3_bias_t, 16>(b8, "b8.txt");
        nnet::load_weights_from_txt<fc1_weight_t, 3456>(w11, "w11.txt");
        nnet::load_weights_from_txt<fc1_bias_t, 24>(b11, "b11.txt");
        nnet::load_weights_from_txt<fc_out_weight_t, 240>(w13, "w13.txt");
        nnet::load_weights_from_txt<fc_out_bias_t, 10>(b13, "b13.txt");
        loaded_weights = true;    }
#endif
    // ****************************************
    // NETWORK INSTANTIATION
    // ****************************************

    // hls-fpga-machine-learning insert layers

    hls::stream<layer2_t> layer2_out("layer2_out");
    #pragma HLS STREAM variable=layer2_out depth=676

    hls::stream<layer3_t> layer3_out("layer3_out");
    #pragma HLS STREAM variable=layer3_out depth=676

    hls::stream<layer4_t> layer4_out("layer4_out");
    #pragma HLS STREAM variable=layer4_out depth=169

    hls::stream<layer5_t> layer5_out("layer5_out");
    #pragma HLS STREAM variable=layer5_out depth=121

    hls::stream<layer6_t> layer6_out("layer6_out");
    #pragma HLS STREAM variable=layer6_out depth=121

    hls::stream<layer7_t> layer7_out("layer7_out");
    #pragma HLS STREAM variable=layer7_out depth=25

    hls::stream<layer8_t> layer8_out("layer8_out");
    #pragma HLS STREAM variable=layer8_out depth=9

    hls::stream<layer9_t> layer9_out("layer9_out");
    #pragma HLS STREAM variable=layer9_out depth=9

    auto& layer10_out = layer9_out;
    hls::stream<layer11_t> layer11_out("layer11_out");
    #pragma HLS STREAM variable=layer11_out depth=1

    hls::stream<layer12_t> layer12_out("layer12_out");
    #pragma HLS STREAM variable=layer12_out depth=1

    hls::stream<layer13_t> layer13_out("layer13_out");
    #pragma HLS STREAM variable=layer13_out depth=1

    nnet::conv_2d_cl<input_t, layer2_t, config2>(input_image, layer2_out, w2, b2); // conv1

    nnet::relu<layer2_t, layer3_t, relu_config3>(layer2_out, layer3_out); // relu1

    nnet::pooling2d_cl<layer3_t, layer4_t, config4>(layer3_out, layer4_out); // pool1

    nnet::conv_2d_cl<layer4_t, layer5_t, config5>(layer4_out, layer5_out, w5, b5); // conv2

    nnet::relu<layer5_t, layer6_t, relu_config6>(layer5_out, layer6_out); // relu2

    nnet::pooling2d_cl<layer6_t, layer7_t, config7>(layer6_out, layer7_out); // pool2

    nnet::conv_2d_cl<layer7_t, layer8_t, config8>(layer7_out, layer8_out, w8, b8); // conv3

    nnet::relu<layer8_t, layer9_t, relu_config9>(layer8_out, layer9_out); // relu3

    nnet::dense<layer9_t, layer11_t, config11>(layer10_out, layer11_out, w11, b11); // fc1

    nnet::relu<layer11_t, layer12_t, relu_config12>(layer11_out, layer12_out); // relu4

    nnet::dense<layer12_t, layer13_t, config13>(layer12_out, layer13_out, w13, b13); // fc_out

    nnet::softmax<layer13_t, result_t, softmax_config14>(layer13_out, layer14_out); // softmax

}

