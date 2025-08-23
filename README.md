# Comparison of FourierGNN to LSTM Seq2Seq for Nasdaq100 Forecasting

Simple comparison between Seq2Seq LSTM and FourierGNN for multihorizon, multivariate time series forecasting on volatile dataset. Theory is that graph should learn some connections within a highly correlated system like a bucket of similar stocks.

## Running

TODO

`python main_lstm.py`

`python main_fgnn.py`

## Citation

FGNN architecture provided by:

```bibtex
@inproceedings{yi2023fouriergnn,
title={Fourier{GNN}: Rethinking Multivariate Time Series Forecasting from a Pure Graph Perspective},
author={Kun Yi and Qi Zhang and Wei Fan and Hui He and Liang Hu and Pengyang Wang and Ning An and Longbing Cao and Zhendong Niu},
booktitle={Thirty-seventh Conference on Neural Information Processing Systems},
year={2023}}
```
