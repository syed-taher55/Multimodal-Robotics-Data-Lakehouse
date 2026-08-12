# Multimodal Robotics Data Lakehouse: Physical AI Telemetry Pipeline

[![Data Architecture: Delta Lake](https://img.shields.io/badge/Architecture-Delta_Lake-blue?style=for-the-badge&logo=apachespark)](https://delta.io/)
[![Engine: PySpark](https://img.shields.io/badge/Engine-PySpark_3.4+-orange?style=for-the-badge&logo=apachespark)](https://spark.apache.org/)
[![Cloud Analytics: Amazon Athena](https://img.shields.io/badge/Analytics-Amazon_Athena-FF9900?style=for-the-badge&logo=amazonaws)](https://aws.amazon.com/athena/)
[![Domain: Physical AI / Robotics](https://img.shields.io/badge/Domain-Physical_AI_&_Robotics-red?style=for-the-badge)](https://perceptyne.com/)

A proof-of-concept (PoC) **Multimodal Data Lakehouse** engineered on **AWS**, **PySpark**, and **Delta Lake**. 

This system solves a critical bottleneck in humanoid robotics and physical AI model training: **ingesting, cleaning, and temporally synchronizing high-frequency, rate-mismatched sensor streams** (Vision, Force/Torque, and Tactile data) into ML-ready datasets for imitation learning and behavioral cloning models.

---

## Technical Problem Statement

Training behavioral cloning policies ($\text{Policy}(\text{Observation}_t) \rightarrow \text{Action}_{t+\Delta t}$) requires unified observation packets at every time step $t$. However, physical robot arms collect data across independent hardware nodes running at vastly different rates:

* **Force/Torque Sensors (100 Hz):** High-frequency contact physics recorded every **10.0 ms**.
* **Tactile Pressure Skins (50 Hz):** Surface pressure and shear/micro-slip events recorded every **20.0 ms**.
* **Wrist RGB Cameras (30 Hz):** Spatial environment video frames captured every **33.3 ms**.

Because hardware clocks run asynchronously, direct relational joins on exact timestamps (`vision.timestamp = force.timestamp`) yield **0% row matches**. Naive joins introduce up to 25+ ms of temporal drift, causing imitation learning models to learn incorrect physics.

### The Solution
This Lakehouse architecture uses PySpark $ASOF$ windowing functions to perform **nearest-neighbor temporal joins**, aligning high-frequency Force/Torque and Tactile streams to the baseline 30 Hz Vision camera frames while bounding temporal alignment jitter to **$< 5.0 \text{ ms}$**.

---

## Medallion System Architecture

```text
                               ┌─────────────────────────┐
                               │  Robotic Arm Telemetry  │
                               │   (Peg-in-a-Hole Task)  │
                               └────────────┬────────────┘
                                            │
                                            ▼
                              ┌───────────────────────────┐
                              │  Single Ingestion Stream  │
                              │  (Raw Nested JSON Logs)   │
                              └────────────┬──────────────┘
                                           │
                                           ▼
                  ┌─────────────────────────────────────────────────┐
                  │  BRONZE LAYER (AWS S3 + Delta Lake)             │
                  │  Immutable Raw Payloads, Schema Enforcement     │
                  └────────────────────────┬────────────────────────┘
                                           │
                                           ▼
                  ┌─────────────────────────────────────────────────┐
                  │  SILVER LAYER (Exploded & Normalized Delta)     │
                  │  Partitioned by (robot_id, date)                │
                  │  Separate tables: F/T, Tactile, Vision          │
                  └────────────────────────┬────────────────────────┘
                                           │
                                           ▼
                  ┌─────────────────────────────────────────────────┐
                  │  GOLD LAYER (Nearest-Neighbor Temporal Sync)    │
                  │  PySpark Window / ASOF Alignment Engine         │
                  │  Sub-5ms Multimodal Tensors for Model Training │
                  └────────────────────────┬────────────────────────┘
                                           │
                                           ▼
                              ┌───────────────────────────┐
                              │   AWS Glue Data Catalog   │
                              │    & Amazon Athena SQL    │
                              └───────────────────────────┘
