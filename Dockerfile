FROM nvcr.io/nvidia/pytorch:26.09-py3

WORKDIR /usr/src/app

RUN apt-get update && apt-get install libgl1 -y

CMD [ "bash" ]