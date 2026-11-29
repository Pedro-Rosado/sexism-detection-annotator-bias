"""Run every task in order, then predict the test set."""
import importlib

STEPS = [
    "task1_baseline",
    "task2_annotator_behaviour",
    "task3_clustering",  # must run before task 6 (chooses the number of clusters)
    "task4_apriori",
    "task5_recommendation",
    "task6_improve_classifier",
    "extension1_text_baselines",
    "extension2_soft_labels",  # chooses the final model
    "predict_test",
    "make_figures",
]

if __name__ == "__main__":
    for step in STEPS:
        print(f"\n\n########## {step} ##########")
        importlib.import_module(step).main()
