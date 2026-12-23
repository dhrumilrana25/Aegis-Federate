![Aegis Federate](cover.svg)

# Aegis Federate

Two simulated hospitals train a shared PyTorch model with Flower. Each client combines five tabular features with two channels of wearable telemetry. The server averages model parameters over **three rounds** while the synthetic examples stay on the clients.

[Client and training loop](edge_nodes/client.py) · [Aggregation strategy](secure_aggregator/server.py) · [Compose services](docker-compose.yml) · [Dashboard](command_center/app.py)

## Run the simulation

Install Docker with Compose. From the repository root in a POSIX shell, build the image using the lowercase [dockerfile](dockerfile), then reuse the image for all four services.

```sh
docker build -f dockerfile -t aegis-local .
for service in $(docker compose -p aegis config --services)
do
  docker tag aegis-local "aegis-${service}"
done
docker compose -p aegis up --no-build
```

Watch the **aggregator logs** for two connected clients and rounds 1 through 3. The server listens on port 8080. If a client starts before the server is ready, restart that client once the aggregator is listening.

Open the [Streamlit dashboard](http://localhost:8501/) to explore how the simulation presents node count, privacy settings and convergence. These charts use simulated values. Changing a slider does not reconfigure Flower.

Stop the services with Ctrl+C, then run `docker compose -p aegis down`.

## Inside one client

| Input | Encoder | Output |
| --- | --- | --- |
| 5 tabular values | Dense layers with ReLU and dropout | 16 values |
| 2 channels × 168 time steps | 1D convolutions and pooling | 32 values |

The client concatenates the 48 values and applies a linear layer and sigmoid. It trains for one local epoch using Adam and binary cross entropy, then returns weights and sample count to Flower’s FedAvg strategy.

## What the demo measures

* Each client generates 100 random examples and random binary labels. Training and evaluation share a data loader. The run demonstrates coordination, and its accuracy has no clinical interpretation.
* The active model is `AegisFusionNet` in [client.py](edge_nodes/client.py). The [alternative model](edge_nodes/model.py) and [synthetic CSV generators](synthetic_gen/) are separate experiments.
* The server banner mentions differential privacy. The active training loop uses standard Adam without Opacus gradient clipping or noise, and the server uses ordinary FedAvg. Treat the setup as a local experiment with synthetic data only.

---

[Dhrumil Rana](https://github.com/dhrumilrana25) · [Portfolio](https://dhrumilrana25.github.io/) · [More projects](https://dhrumilrana25.github.io/#projects)
