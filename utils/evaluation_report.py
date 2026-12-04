"""Report pooled scores and the distribution of scores across generation repeats."""
import csv
import json
import math
import os
import statistics

# One scalar per metric per evaluation; mean/std are only added by summarize().
METRIC_SOURCES = {
    "js_distance": "js_distance",
    "js_radius": "js_radius",
    "js_duration": "js_duration",
    "js_locfreqs_grid": "js_locfreqs_grid",
    "Dest_ACC": "dest_acc",
    "LCSS": "lcss",
}
GROUP_KEYS = ("run_id", "model", "seed", "city", "mode", "checkpoint", "test_path")
POOLED_METRIC_SOURCES = {
    **METRIC_SOURCES,
    "Dest_ACC_best": "dest_acc_best",
    "LCSS_best": "lcss_best",
}
POOLED_FIELDS = (*GROUP_KEYS, "requested_repeats", "samples_per_od", "num_od", "num_generated",
                 "result_paths", "experiment_mode", "trained_cities", *POOLED_METRIC_SOURCES)


def collect_metrics(metrics, *, pooled=False):
    sources = POOLED_METRIC_SOURCES if pooled else METRIC_SOURCES
    result = {name: float(metrics[source]) for name, source in sources.items()}
    for name, value in result.items():
        if not math.isfinite(value):
            raise ValueError(f"Non-finite evaluation metric: {name}={value}")
    return result


def summarize(rows):
    result = {key: rows[0][key] for key in GROUP_KEYS}
    result.update(completed_repeats=len(rows), requested_repeats=rows[0]["requested_repeats"])
    for key in METRIC_SOURCES:
        values = [row[key] for row in rows]
        result[key + "_mean"] = statistics.mean(values)
        result[key + "_std"] = statistics.stdev(values) if len(values) > 1 else None
    return result


def export_reports(output_dir, rows, pooled_rows=()):
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[key] for key in GROUP_KEYS), []).append(row)
    summaries = [summarize(group) for group in groups.values()]
    for name, records, fields in (("evaluation_runs", rows, list(rows[0])),
                                  ("evaluation_summary", summaries, list(summaries[0])),
                                  ("evaluation_pooled", pooled_rows, POOLED_FIELDS)):
        path = os.path.join(output_dir, name + ".csv")
        # UTF-8 BOM for Excel; means and SDs remain separate numeric columns.
        with open(path + ".tmp", "w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for record in records:
                formatted = {key: f"{value:.4f}" if isinstance(value, float) else value
                             for key, value in record.items()}
                if "result_paths" in record:
                    formatted["result_paths"] = json.dumps(record["result_paths"], ensure_ascii=False)
                writer.writerow(formatted)
        os.replace(path + ".tmp", path)
    path = os.path.join(output_dir, "evaluation_metrics.json")
    with open(path + ".tmp", "w", encoding="utf-8") as stream:
        json.dump({"protocol": "independent_evaluation_one_per_od",
                   "primary_result": "pooled", "pooled_protocol": "all_samples_per_od_one_ground_truth",
                   "rng_policy": "existing_global_stream_no_reseeding", "std_ddof": 1,
                   "pooled": pooled_rows, "runs": rows, "summaries": summaries}, stream,
                  indent=2, ensure_ascii=False, allow_nan=False)
    os.replace(path + ".tmp", path)


def log_summary(logger, rows, pooled=None):
    result = summarize(rows)
    if pooled is not None:
        logger(f"[EvaluationPooled][{pooled['city']}][{pooled['mode']}] "
               f"samples_per_od={pooled['samples_per_od']} (Best@{pooled['samples_per_od']})")
        logger("\t".join(("city", "mode", "statistic", *POOLED_METRIC_SOURCES)))
        logger("\t".join((pooled["city"], pooled["mode"], "pooled",
                          *(f"{pooled[key]:.4f}" for key in POOLED_METRIC_SOURCES))))
        result["pooled"] = pooled
    logger(f"[EvaluationSummary][{result['city']}][{result['mode']}] "
           f"repeats={len(rows)}; sample SD across generation evaluations (ddof=1), not training SD")
    logger("\t".join(("city", "mode", "statistic", *METRIC_SOURCES)))
    for row in rows:
        logger("\t".join((row["city"], row["mode"], f"repeat{row['repeat']}",
                          *(f"{row[key]:.4f}" for key in METRIC_SOURCES))))
    for statistic in ("mean", "std"):
        values = [result[key + "_" + statistic] for key in METRIC_SOURCES]
        logger("\t".join((result["city"], result["mode"], statistic,
                          *("NA" if value is None else f"{value:.4f}" for value in values))))
    return result
