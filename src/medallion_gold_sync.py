import os
from delta import configure_spark_with_delta_pip
from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    abs as spark_abs,
)
from pyspark.sql.functions import (
    col,
    current_timestamp,
    round as spark_round,
    row_number,
)
from pyspark.sql.window import Window


def create_spark_session() -> SparkSession:
    builder = (
        SparkSession.builder.appName("Perceptyne-Robotics-Gold-Sync")
        .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
        .config(
            "spark.sql.catalog.spark_catalog",
            "org.apache.spark.sql.delta.catalog.DeltaCatalog",
        )
        .config("spark.sql.shuffle.partitions", "4")
        .master("local[*]")
    )
    return configure_spark_with_delta_pip(builder).getOrCreate()


def run_gold_synchronization_pipeline():
    spark = create_spark_session()
    spark.sparkContext.setLogLevel("WARN")

    delta_base_path = "./data/delta"

    print("--- [GOLD LAYER] Synchronizing Multimodal Streams ---")

    # Read Silver Delta Tables
    vision_df = spark.read.format("delta").load(
        f"{delta_base_path}/silver_vision"
    )
    ft_df = spark.read.format("delta").load(
        f"{delta_base_path}/silver_force_torque"
    )
    tactile_df = spark.read.format("delta").load(
        f"{delta_base_path}/silver_tactile"
    )

    # =========================================================================
    # 1. NEAREST-NEIGHBOR JOIN: FORCE/TORQUE (100 Hz) -> VISION (30 Hz)
    # =========================================================================
    # Candidate join on session_id within a tight +/- 0.05s time window
    ft_candidates = (
        vision_df.alias("v")
        .join(
            ft_df.alias("ft"),
            (col("v.session_id") == col("ft.session_id"))
            & (
                spark_abs(col("v.vision_timestamp") - col("ft.ft_timestamp"))
                <= 0.05
            ),
            "inner",
        )
        .select(
            col("v.robot_id").alias("robot_id"),
            col("v.date").alias("date"),
            col("v.session_id").alias("session_id"),
            col("v.task_id").alias("task_id"),
            col("v.vision_timestamp").alias("vision_timestamp"),
            col("v.camera_id").alias("camera_id"),
            col("v.frame_s3_path").alias("frame_s3_path"),
            col("v.bounding_box").alias("bounding_box"),
            col("ft.ft_timestamp").alias("ft_timestamp"),
            col("ft.x_force").alias("x_force"),
            col("ft.y_force").alias("y_force"),
            col("ft.z_force").alias("z_force"),
            spark_abs(col("v.vision_timestamp") - col("ft.ft_timestamp")).alias(
                "ft_delta_sec"
            ),
        )
    )

    # Window function to pick the single nearest FT timestamp per Vision frame
    ft_window = Window.partitionBy("session_id", "vision_timestamp").orderBy(
        col("ft_delta_sec").asc()
    )

    ft_synced = (
        ft_candidates.withColumn("ft_rank", row_number().over(ft_window))
        .filter(col("ft_rank") == 1)
        .drop("ft_rank")
    )

    # =========================================================================
    # 2. NEAREST-NEIGHBOR JOIN: TACTILE (50 Hz) -> SYNCHRONIZED VISION+FT
    # =========================================================================
    tactile_candidates = (
        ft_synced.alias("synced")
        .join(
            tactile_df.alias("tac"),
            (col("synced.session_id") == col("tac.session_id"))
            & (
                spark_abs(
                    col("synced.vision_timestamp")
                    - col("tac.tactile_timestamp")
                )
                <= 0.05
            ),
            "left",  # Left join handles potential missing tactile hardware packets
        )
        .select(
            col("synced.*"),
            col("tac.tactile_timestamp").alias("tactile_timestamp"),
            col("tac.micro_slip_detected").alias("micro_slip_detected"),
            col("tac.pressure_value").alias("pressure_value"),
            spark_abs(
                col("synced.vision_timestamp") - col("tac.tactile_timestamp")
            ).alias("tac_delta_sec"),
        )
    )

    tactile_window = Window.partitionBy(
        "session_id", "vision_timestamp"
    ).orderBy(col("tac_delta_sec").asc_nulls_last())

    gold_unified_df = (
        tactile_candidates.withColumn(
            "tac_rank", row_number().over(tactile_window)
        )
        .filter(col("tac_rank") == 1)
        .drop("tac_rank")
        # Express temporal sync jitter in milliseconds for quality audit
        .withColumn(
            "ft_sync_jitter_ms", spark_round(col("ft_delta_sec") * 1000, 2)
        )
        .withColumn(
            "tactile_sync_jitter_ms",
            spark_round(col("tac_delta_sec") * 1000, 2),
        )
        .withColumn("_gold_processed_at", current_timestamp())
        .select(
            "robot_id",
            "date",
            "session_id",
            "task_id",
            "vision_timestamp",
            "camera_id",
            "frame_s3_path",
            "bounding_box",
            "x_force",
            "y_force",
            "z_force",
            "micro_slip_detected",
            "pressure_value",
            "ft_sync_jitter_ms",
            "tactile_sync_jitter_ms",
            "_gold_processed_at",
        )
    )

    # Write out to Gold Delta Lake
    gold_path = f"{delta_base_path}/gold_multimodal_synchronized"
    gold_unified_df.write.format("delta").partitionBy(
        "robot_id", "date"
    ).mode("overwrite").save(gold_path)

    print(
        f"✅ Gold Synchronized Delta Table ({gold_unified_df.count()} frames) written to: {gold_path}"
    )


if __name__ == "__main__":
    run_gold_synchronization_pipeline()