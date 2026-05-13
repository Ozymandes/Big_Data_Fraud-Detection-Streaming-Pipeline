import getpass
import time
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import StructType, StructField, DoubleType, IntegerType

USER = getpass.getuser()
BASE = f"/user/{USER}/fake_streaming"


SCHEMA = StructType(
    [StructField("Time", DoubleType(), True)] +
    [StructField(f"V{i}", DoubleType(), True) for i in range(1, 29)] +
    [StructField("Amount", DoubleType(), True),
     StructField("Class", IntegerType(), True)]
)
ORIGINAL_COLS = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount", "Class"]


def list_chunks(spark, hdfs_dir: str):
    """Use the Hadoop FileSystem API to list chunk paths in sorted order."""
    sc = spark.sparkContext
    hadoop = sc._jvm.org.apache.hadoop
    path = hadoop.fs.Path(hdfs_dir)
    fs = path.getFileSystem(sc._jsc.hadoopConfiguration())
    statuses = fs.listStatus(path)
    paths = [s.getPath().toString() for s in statuses
             if s.getPath().getName().endswith(".csv")]
    return sorted(paths)


def transform(df):
    """Cleaning + lightweight feature engineering applied to every chunk."""
    return (df
            .dropna(how="any")                       
            .filter(F.col("Amount") >= 0)            
            .filter(F.col("Time") >= 0)
            .withColumn("hour",                     
                        (F.col("Time") / 3600 % 24).cast("int")))


def add_checksum(df):
    """MD5 over all original columns, concatenated with '|' as a delimiter."""
    return df.withColumn(
        "checksum",
        F.md5(F.concat_ws("|", *[F.col(c).cast("string") for c in ORIGINAL_COLS]))
    )


def main():
    spark = (SparkSession.builder
             .appName("FakeStreamingETL")
             .config("spark.sql.shuffle.partitions", "4")
             .config("spark.sql.adaptive.enabled", "true")
             .getOrCreate())
    spark.sparkContext.setLogLevel("WARN")

    chunks = list_chunks(spark, f"{BASE}/streaming_input/")
    print(f"Found {len(chunks)} chunk(s) in streaming_input/\n")

   
    seen: set[str] = set()

    total_in, total_new, total_dup = 0, 0, 0

    for i, path in enumerate(chunks):
        t0 = time.time()
        print(f"=== Chunk {i+1}/{len(chunks)}: {path.split('/')[-1]} ===")

       
        raw = spark.read.schema(SCHEMA).option("header", True).csv(path)
        within = (add_checksum(transform(raw))
                  .dropDuplicates(["checksum"])
                  .cache())

       
        chunk_checksums = {r.checksum for r in within.select("checksum").collect()}
        dup_checksums = chunk_checksums & seen
        new_checksums = chunk_checksums - seen

        n_in = len(chunk_checksums)
        n_dup = len(dup_checksums)
        n_new = len(new_checksums)

   
        out_path = f"{BASE}/processed/chunk_{i:03d}"
        if n_dup > 0:
           
            dup_df = spark.createDataFrame(
                [(c,) for c in dup_checksums], ["checksum"]
            )
            new_rows = within.join(dup_df, on="checksum", how="left_anti")
            dup_rows = within.join(dup_df, on="checksum", how="inner")
            new_rows.write.mode("overwrite").parquet(out_path)
            dup_rows.write.mode("overwrite").parquet(
                f"{BASE}/duplicates/chunk_{i:03d}"
            )
        else:
            within.write.mode("overwrite").parquet(out_path)

       
        seen.update(new_checksums)
        within.unpersist(blocking=False)

        total_in += n_in
        total_new += n_new
        total_dup += n_dup
        print(f"   rows={n_in}  new={n_new}  duplicates={n_dup}  "
              f"elapsed={time.time()-t0:.1f}s\n")

        
        time.sleep(1)


    print(f"Writing manifest with {len(seen):,} unique checksums ...")
    manifest = spark.createDataFrame([(c,) for c in seen], ["checksum"])
    (manifest.coalesce(1)
             .write.mode("overwrite")
             .parquet(f"{BASE}/checksums/manifest"))

    print("\n=== Stream complete ===")
    print(f"  total rows processed: {total_in}")
    print(f"  unique kept:          {total_new}")
    print(f"  duplicates filtered:  {total_dup}")
    print(f"  manifest:             {BASE}/checksums/manifest")

    spark.stop()


if __name__ == "__main__":
    main()
