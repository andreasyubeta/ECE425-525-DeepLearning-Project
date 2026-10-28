# ECE425-525-DeepLearning-Project
Interactive streamlit app to educate experience students of Deep Learning on
different methods of making "harware friendly" edge deployable transformer 
models.

The Streamlit application lives in [`streamlit_app/`](streamlit_app/README.md),
which includes setup and run instructions.

Using 1 layer, 2 heads, d_model=64, d_ff=128, max_len=32 architecture

We will develop four small transformer-based sentiment classification models using PyTorch. They will use the same text preprocessing and training dataset.  

 

Models will have: 

One transformer encoder layer  

Two attention heads 

An embedding dimension of 64 

Maximum input length of 32 tokens 

Vocabulary of roughly 6000 commonly occuring tokens 

A feedforward network  

A final sentiment classification layer  

 

 

Models: 

Conventional Transformer  

32-bit floating point weights and activations  

Implement token embeddings, positional embeddings, multi-head attention, normalization, feedforward, and output layer.  

8-Bit Quantized 

8-bit integer quantized version of the base 32-bit model.  

This will focus on the quantization of the linear layers while leaving floating point operations unchanged 

BNN Transformer  

We plan to modify the conventional transformer by replacing linear layers with binary-weight layers. Starting with binarizing the weight matrices for the query, key, and value in the attention calculation.  

We plan to use a straight-through gradient estimator, so that the model can be trained using gradient-based optimization. 

We propose to initialize the BNN with weights from the conventional transformer and then tune with the binary-weight projections.  

We plan to retain the FP activations, normalizations, and softmax.  

SNN Transformer  

We plan to begin with conventional token embeddings, and then convert them into spiking activity  

Neurons will accumulate input over time and then produce a spike after reaching a threshold value.  

We plan to leverage the snnTorch library to implement the neurons 

Attention will use spike-based query, key, and value representations 

Instead of applying conventional softmax, the proposed strategy will be to calculate the token interactions from spike coincidences and aggregate the values. The model will process the inputs over simulation timesteps and then aggregate over time to find positive or negative sentiment prediction.  

We plan to start with 2 and then move to 4 timesteps after developing the functional model.  

WE will need to write a custom module to compute element-wise logical operations or binary matrix multiplications across sequence tokens over time.
