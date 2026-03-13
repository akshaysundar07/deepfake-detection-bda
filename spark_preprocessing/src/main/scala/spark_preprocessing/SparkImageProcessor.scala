package spark_preprocessing

import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.functions._

object SparkImageProcessor {

  def main(args: Array[String]): Unit = {

    val spark = SparkSession.builder()
      .appName("Real vs Fake Face Preprocessing")
      .getOrCreate()

    import spark.implicits._

    // ✅ CORRECT INPUT PATH (CHANGE ONLY IF YOUR DATA IS DIFFERENT)
    val inputPath =
      "hdfs://namenode:8020/user/root/data/140k-real-and-fake-faces/real_vs_fake/real-vs-fake/*/*"

    // ✅ OUTPUT PATH
    val outputPath =
      "hdfs://namenode:8020/user/spark/processed_images_parquet"

    // ---------------------------------------
    // Read images (Spark built-in image reader)
    // ---------------------------------------
    val imagesDF = spark.read
      .format("image")
      .option("dropInvalid", true)
      .load(inputPath)

    // ---------------------------------------
    // Extract label from folder name
    // ---------------------------------------
    val finalDF = imagesDF.select(
      element_at(split($"image.origin", "/"), -1).as("filename"),
      element_at(split($"image.origin", "/"), -2).as("label"),
      $"image.data".as("image_bytes")   // store raw bytes
    )

    // ---------------------------------------
    // Write as Parquet (NO SHUFFLE NEEDED)
    // ---------------------------------------
    finalDF
      .repartition(50)     // safe partition size
      .write
      .mode("overwrite")
      .parquet(outputPath)

    spark.stop()
  }
}
