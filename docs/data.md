# External data setup

Obtain the original DCRNN METR-LA HDF5 and compatible METR-LA road adjacency separately under the source provider’s terms. Use the official DCRNN README’s download route and its graph link. Keep the files outside the source checkout. The benchmark has 207 sensors and five-minute sampling. The independent reproduction uses the locked HDF5 prefix loader. [DCRNN data instructions](https://github.com/liyaguang/DCRNN#data-preparation) · [DCRNN road pickle](https://github.com/liyaguang/DCRNN/blob/master/data/sensor_graph/adj_mx.pkl)

| External file relative to `--data-root` | Identity |
|---|---|
| `metr-la.h5` | Original benchmark HDF5. The declared whole-file reference is `64784b76d6fb8ec9bff4b6decafb354da2bb37840468fdccee5044e511277c05`. The scoped loader verifies the exact permitted speed prefix and metadata against `DONOR_PROTOCOL.json` and `SPLIT_LOCK.json`. |
| `sensor_graph/adj_mx.pkl` | Physical road graph. Required SHA-256 `a35687c6e15aa228dc45027b0ed2a0ea0f4ec78f573deb992c595092d12f61b3`. Verify the trusted pickle prior to deserializing it. Graph normalization and sensor order also match the archived receipt. |

Use the exact pinned inputs. A path name or equivalent dimensions alone do not establish identity. If the upstream variant differs from the known digest, stop and resolve its provenance. The independent loader reads only the eligible speed prefix, while using time and sensor metadata to verify the split. Training and validation archive outputs must be kept outside the repository. The HDF5, graph, node mappings and derived origin archives remain separate from the release artifacts.
