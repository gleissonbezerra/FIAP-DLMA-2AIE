FROM us-central1-docker.pkg.dev/tpu-pytorch-releases/docker/xla:nightly_3.13_tpuvm

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update -y 

RUN apt-get install libopenblas-dev -y

# Copy Apache license.
RUN wget https://raw.githubusercontent.com/GoogleCloudPlatform/vertex-ai-samples/main/LICENSE

RUN pip install transformers==4.53.1
RUN pip install datasets==3.6.0
RUN pip install trl==0.19.1 peft==0.16.0
RUN pip install accelerate==1.8.1
RUN pip install google-cloud-storage==3.2.0
RUN pip install google-auth==2.40.3

RUN pip list

# Copy other licenses.
RUN wget -O MIT_LICENSE https://github.com/pytest-dev/pytest/blob/main/LICENSE
RUN wget -O BSD_LICENSE https://github.com/pytorch/xla/blob/master/LICENSE
RUN wget -O BSD-3_LICENSE https://github.com/pytorch/pytorch/blob/main/LICENSE

WORKDIR /
COPY train.py train.py
ENV PYTHONPATH ./

ENTRYPOINT ["python", "train.py"]