import os
from delta import configure_spark_with_delta_pip
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, current_timestamp, explode
from pyspark.sql.types import (
    ArrayType,
    BooleanType,
    DoubleType,
    StringType,
    StructType,
    StructField, StringType, DoubleType, ArrayType, BooleanType

)


def create_spark_session() -> SparkSession:
    """Initializes a local PySpark session configured with Delta Lake support."""
    builder = (
        SparkSession.builder.appName("Perceptyne-Robotics-Bronze-Silver")
        .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
        .config(
            "spark.sql.catalog.spark_catalog",
            "org.apache.spark.sql.delta.catalog.DeltaCatalog",
        )
        .config("spark.sql.shuffle.partitions", "4")  # Optimized for local Mac
        .master("local[*]")
    )
    return configure_spark_with_delta_pip(builder).getOrCreate()


# Define Strict Schema for Telemetry Ingestion (Schema Enforcement)
TELEMETRY_SCHEMA = StructType(
    [
        StructField("robot_id", StringType(), False),
        StructField("task_id", StringType(), False),
        StructField("session_id", StringType(), False),
        StructField("session_timestamp", StringType(), False),
        StructField("date", StringType(), False),
        StructField(
            "telemetry",
            StructType(
                [
                    StructField(
                        "force_torque",
                        ArrayType(
                            StructType(
                                [
                                    StructField(
                                        "timestamp", DoubleType(), False
                                    ),
                                    StructField(
                                        "x_force", DoubleType(), False
                                    ),
                                    StructField(
                                        "y_force", DoubleType(), False
                                    ),
                                    StructField(
                                        "z_force", DoubleType(), False
                                    ),
                                ]
                            )
                        ),
                    ),
                    StructField(
                        "tactile",
                        ArrayType(
                            StructType(
                                [
                                    StructField(
                                        "timestamp", DoubleType(), False
                                    ),
                                    StructField(
                                        "micro_slip_detected",
                                        BooleanType(),
                                        True,
                                    ),
                                    StructField(
                                        "pressure_value", DoubleType(), True
                                    ),
                                ]
                            )
                        ),
                    ),
                    StructField(
                        "vision",
                        ArrayType(
                            StructType(
                                [
                                    StructField(
                                        "timestamp", DoubleType(), False
                                    ),
                                    StructField(
                                        "camera_id", StringType(), False
                                    ),
                                    StructField(
                                        "frame_s3_path", StringType(), False
                                    ),
                                    StructField(
                                        "bounding_box",
                                        ArrayType(DoubleType()),
                                        False,
                                    ),
                                ]
                            )
                        ),
                    ),
                ]
            ),
        ),
    ]
)


def run_bronze_to_silver_pipeline():
    spark = create_spark_session()
    spark.sparkContext.setLogLevel("WARN")

    raw_json_path = "./data/raw/*.json"
    delta_base_path = "./data/delta"

    print("--- [BRONZE LAYER] Ingesting Raw JSON Telemetry ---")

    # 1. READ RAW JSON WITH SCHEMA ENFORCEMENT
    raw_df = (
        spark.read.schema(TELEMETRY_SCHEMA)
        .option("multiline", "true")
        .json(raw_json_path)
    )

    # Append ingestion metadata
    bronze_df = raw_df.withColumn("_ingested_at", current_timestamp())

    # Write to Bronze Delta Table
    bronze_path = f"{delta_base_path}/bronze_telemetry"
    bronze_df.write.format("delta").mode("overwrite").save(bronze_path)
    print(f"✅ Bronze Delta Table written to: {bronze_path}")

    # ==========================================
    # 2. SILVER LAYER (EXPLODE & NORMALIZE)
    # ==========================================
    print("--- [SILVER LAYER] Normalizing Modal Telemetry Streams ---")

    # Read back from Bronze
    bronze_delta = spark.read.format("delta").load(bronze_path)

    # --- A. SILVER FORCE / TORQUE (100 Hz) ---
    silver_ft_df = (
        bronze_delta.select(
            col("robot_id"),
            col("date"),
            col("session_id"),
            col("task_id"),
            explode(col("telemetry.force_torque")).alias("ft"),
        )
        .select(
            col("robot_id"),
            col("date"),
            col("session_id"),
            col("task_id"),
            col("ft.timestamp").alias("ft_timestamp"),
            col("ft.x_force"),
            col("ft.y_force"),
            col("ft.z_force"),
        )
        .filter(col("ft_timestamp").isNotNull())
    )

    ft_path = f"{delta_base_path}/silver_force_torque"
    silver_ft_df.write.format("delta").partitionBy(
        "robot_id", "date"
    ).mode("overwrite").save(ft_path)
    print(
        f"✅ Silver Force/Torque Delta Table ({silver_ft_df.count()} rows) -> {ft_path}"
    )

    # --- B. SILVER TACTILE (50 Hz) ---
    silver_tactile_df = (
        bronze_delta.select(
            col("robot_id"),
            col("date"),
            col("session_id"),
            col("task_id"),
            explode(col("telemetry.tactile")).alias("tac"),
        )
        .select(
            col("robot_id"),
            col("date"),
            col("session_id"),
            col("task_id"),
            col("tac.timestamp").alias("tactile_timestamp"),
            col("tac.micro_slip_detected"),
            col("tac.pressure_value"),
        )
        .filter(col("tactile_timestamp").isNotNull())
    )

    tactile_path = f"{delta_base_path}/silver_tactile"
    silver_tactile_df.write.format("delta").partitionBy(
        "robot_id", "date"
    ).mode("overwrite").save(tactile_path)
    print(
        f"✅ Silver Tactile Delta Table ({silver_tactile_df.count()} rows) -> {tactile_path}"
    )

    # --- C. SILVER VISION METADATA (30 Hz) ---
    silver_vision_df = (
        bronze_delta.select(
            col("robot_id"),
            col("date"),
            col("session_id"),
            col("task_id"),
            explode(col("telemetry.vision")).alias("vis"),
        )
        .select(
            col("robot_id"),
            col("date"),
            col("session_id"),
            col("task_id"),
            col("vis.timestamp").alias("vision_timestamp"),
            col("vis.camera_id"),
            col("vis.frame_s3_path"),
            col("vis.bounding_box"),
        )
        .filter(col("vision_timestamp").isNotNull())
    )

    vision_path = f"{delta_base_path}/silver_vision"
    silver_vision_df.write.format("delta").partitionBy(
        "robot_id", "date"
    ).mode("overwrite").save(vision_path)
    print(
        f"✅ Silver Vision Delta Table ({silver_vision_df.count()} rows) -> {vision_path}"
    )


if __name__ == "__main__":
    run_bronze_to_silver_pipeline()