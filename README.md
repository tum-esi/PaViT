# Patches against Vision Transformers (PaViT)

This repository contains the code to our work **"Short: PaViT – Patches Against Vision Transformers"** where we create physical adversarial patches to attack transformer-based traffic sign classification. 

## Requirements
* Python >= 3.12 (Tested with 3.12.3)
* CUDA capable GPU and installed CUDA drivers (Tested with NVidia RTX 6000 Blackwell)
* Docker

## Preparation
* Build the Docker container:

```bash
docker build -f Dockerfile -t pavit .
```

* Run the Docker container:

```bash
docker run -it --rm -v $(pwd):/usr/src/app --shm-size=20gb --device nvidia.com/gpu=all pavit
```

## Run PaViT
* Start the Docker container (see [Preparation](#preparation))
* Inside the container: Install the dependencies `pip install -r requirements.txt`
* Run the actual patch generation `python pavit_create_patch.py`

## Output
* The script will generate the ensemble model patches of all input images in a newly created folder `images`.