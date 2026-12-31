FROM apache/spark:3.5.1

USER root

RUN python3 -m pip install --no-cache-dir \
    numpy \
    pandas \
    kafka-python

# Shared data generator and the Spark job modules are mounted here by docker-compose.
ENV PYTHONPATH=/opt/common:/opt/spark_app
ENV PATH="/opt/spark/bin:${PATH}"

RUN mkdir -p /home/spark/.ivy2 && chown -R spark:spark /home/spark/.ivy2

USER spark
