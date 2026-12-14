from guardian_of_truth.data import summarize_dataset


def test_included_dataset_counts():
    base = summarize_dataset("data/training/training_data_labeled.csv")
    hot = summarize_dataset("data/training/training_data_labeled_hot.csv")
    subtle = summarize_dataset("data/training/training_data_labeled_subtle.csv")
    public = summarize_dataset("data/bench/knowledge_bench_public.csv")
    assert (base.rows, hot.rows, subtle.rows, public.rows) == (4001, 3318, 327, 1044)
    assert base.hallucinations == 898
    assert hot.hallucinations == 1575
    assert subtle.hallucinations == 46
    assert public.hallucinations == 566
