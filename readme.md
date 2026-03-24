Code Description

The code uses the PyTorch Lightning framework. The pre-training code (contract_Pretraining.py) references parts of the implementation from https://github.com/allenai/longformer.

Dataset

The contract addresses in the pre-training dataset are sourced from https://github.com/rcamino/honeypot-detection and crawled using the Infura API.
The fine-tuning dataset can be found at https://github.com/MANDO-Project/ge-sc-transformer.