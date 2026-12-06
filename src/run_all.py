import preprocess
import train_models
import evaluate_models
import feature_group_experiments
import plot_results


def main():
    print("Starting full phishing detection experiment pipeline...")
    preprocess.main()
    train_models.main()
    evaluate_models.main()
    feature_group_experiments.main()
    plot_results.main()
    print("Pipeline complete.")
    print("Generated output in results/ and report/figures/")


if __name__ == "__main__":
    main()
