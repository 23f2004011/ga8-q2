
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
import hashlib
import json
import math
from datetime import datetime, timezone


app = FastAPI()

# Stores successful selection responses and their original input.
# Key = runId
runs = {}


# ---------------------------------------------------------
# Basic helpers
# ---------------------------------------------------------

def error_response(code):
    return {
        "error": code
    }


def is_safe_int(x):
    # bool is technically an int in Python, so explicitly reject it.
    return (
        isinstance(x, int)
        and not isinstance(x, bool)
        and x >= 0
        and x <= 9007199254740991
    )


def is_finite_number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def utf8_key(value):
    return str(value).encode("utf-8")


def parse_timestamp(value):
    """
    Accept:
    YYYY-MM-DDTHH:mm:ss
    YYYY-MM-DDTHH:mm:ss.s
    YYYY-MM-DDTHH:mm:ss.ss
    YYYY-MM-DDTHH:mm:ss.sss
    followed by Z or ±HH:mm.
    """

    if not isinstance(value, str):
        return None

    # Python understands +00:00 but not Z on some versions.
    text = value
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"

    try:
        dt = datetime.fromisoformat(text)

        # Timestamp must contain timezone information.
        if dt.tzinfo is None:
            return None

        return dt.astimezone(timezone.utc)
    except Exception:
        return None


def compact_json(obj):
    return json.dumps(
        obj,
        ensure_ascii=False,
        separators=(",", ":")
    )


def calculate_digest(train_ids, eval_ids, feature_names):
    # Exact required key order.
    obj = {
        "trainRowIds": train_ids,
        "evalRowIds": eval_ids,
        "featureNames": feature_names,
    }

    raw = compact_json(obj).encode("utf-8")

    return hashlib.sha256(raw).hexdigest()


# ---------------------------------------------------------
# Validate common selection input
# ---------------------------------------------------------

def validate_selection(body):
    required = [
        "phase",
        "runId",
        "forbiddenFeatures",
        "numTrialsLimit",
        "rows",
        "trials",
    ]

    for key in required:
        if key not in body:
            return False

    if body.get("phase") != "select":
        return False

    run_id = body["runId"]

    if (
        not isinstance(run_id, str)
        or not run_id
        or len(run_id) > 128
    ):
        return False

    forbidden = body["forbiddenFeatures"]

    if not isinstance(forbidden, list):
        return False

    if not all(isinstance(x, str) for x in forbidden):
        return False

    limit = body["numTrialsLimit"]

    if (
        not isinstance(limit, int)
        or isinstance(limit, bool)
        or limit <= 0
        or limit > 9007199254740991
    ):
        return False

    rows = body["rows"]

    if not isinstance(rows, list) or len(rows) == 0:
        return False

    trials = body["trials"]

    if not isinstance(trials, list):
        return False

    return True


# ---------------------------------------------------------
# Selection phase
# ---------------------------------------------------------

def select_phase(body):

    if not validate_selection(body):
        return {
            "runId": body.get("runId", ""),
            "selectedTrialId": None,
            "trainRowIds": [],
            "evalRowIds": [],
            "featureNames": [],
            "datasetDigest": None,
            "reasonCodes": ["INVALID_INPUT"],
        }

    run_id = body["runId"]
    forbidden = set(body["forbiddenFeatures"])
    rows = body["rows"]
    trials = body["trials"]
    limit = body["numTrialsLimit"]

    reasons = []

    # -----------------------------------------------------
    # Trial validation
    # -----------------------------------------------------

    if len(trials) > limit:
        reasons.append("TRIAL_LIMIT_EXCEEDED")

    trial_ids = set()

    for trial in trials:
        if not isinstance(trial, dict):
            reasons.append("INVALID_INPUT")
            continue

        tid = trial.get("trialId")

        if not is_safe_int(tid):
            reasons.append("INVALID_INPUT")
        elif tid in trial_ids:
            reasons.append("INVALID_INPUT")
        else:
            trial_ids.add(tid)

        if trial.get("status") not in ("SUCCEEDED", "FAILED"):
            reasons.append("INVALID_INPUT")

        if "evalMetric" not in trial:
            reasons.append("INVALID_INPUT")

        elif trial["status"] == "SUCCEEDED":
            if not is_finite_number(trial["evalMetric"]):
                # A successful trial with non-finite metric is simply
                # not eligible for selection.
                pass

    # -----------------------------------------------------
    # Validate rows
    # -----------------------------------------------------

    row_ids = set()
    parsed_rows = []

    for row in rows:

        if not isinstance(row, dict):
            reasons.append("INVALID_INPUT")
            continue

        row_id = row.get("id")

        if not isinstance(row_id, str) or not row_id:
            reasons.append("INVALID_INPUT")
            continue

        if row_id in row_ids:
            reasons.append("INVALID_INPUT")
            continue

        row_ids.add(row_id)

        entity = row.get("entity")

        if not isinstance(entity, str) or not entity:
            reasons.append("INVALID_INPUT")
            continue

        event_time = parse_timestamp(row.get("eventTime"))
        prediction_time = parse_timestamp(row.get("predictionTime"))

        if event_time is None or prediction_time is None:
            reasons.append("INVALID_INPUT")
            continue

        version = row.get("version")

        if not is_safe_int(version):
            reasons.append("INVALID_INPUT")
            continue

        split = row.get("split")

        if split not in ("TRAIN", "EVAL"):
            reasons.append("INVALID_INPUT")
            continue

        features = row.get("features")

        if not isinstance(features, dict):
            reasons.append("INVALID_INPUT")
            continue

        feature_map = {}

        feature_bad = False

        for name, feature in features.items():

            if not isinstance(name, str):
                feature_bad = True
                break

            if not isinstance(feature, dict):
                feature_bad = True
                break

            if "value" not in feature or "availableAt" not in feature:
                feature_bad = True
                break

            available_at = parse_timestamp(feature["availableAt"])

            if available_at is None:
                feature_bad = True
                break

            feature_map[name] = {
                "availableAt": available_at
            }

        if feature_bad:
            reasons.append("INVALID_INPUT")
            continue

        parsed_rows.append({
            "id": row_id,
            "entity": entity,
            "eventTime": event_time,
            "predictionTime": prediction_time,
            "version": version,
            "split": split,
            "features": feature_map,
        })

    # Any malformed selection means no digest.
    if reasons:
        reasons = sorted(set(reasons), key=utf8_key)

        return {
            "runId": run_id,
            "selectedTrialId": None,
            "trainRowIds": [],
            "evalRowIds": [],
            "featureNames": [],
            "datasetDigest": None,
            "reasonCodes": reasons,
        }

    # -----------------------------------------------------
    # Deduplicate rows
    #
    # Key = entity + UTC(eventTime)
    # Keep:
    #   1. highest version
    #   2. UTF-8 smallest ID on version tie
    # -----------------------------------------------------

    groups = {}

    for row in parsed_rows:

        key = (
            row["entity"],
            row["eventTime"].isoformat()
        )

        if key not in groups:
            groups[key] = row
        else:
            current = groups[key]

            if row["version"] > current["version"]:
                groups[key] = row

            elif (
                row["version"] == current["version"]
                and utf8_key(row["id"]) < utf8_key(current["id"])
            ):
                groups[key] = row

    retained = list(groups.values())

    # -----------------------------------------------------
    # Check eligible features
    #
    # Feature must:
    #   - appear in every retained row
    #   - not be forbidden
    #   - availableAt <= predictionTime for EVERY row
    # -----------------------------------------------------

    if not retained:
        feature_names = []
    else:

        common_features = set(retained[0]["features"].keys())

        for row in retained[1:]:
            common_features &= set(row["features"].keys())

        eligible = []

        for feature_name in common_features:

            if feature_name in forbidden:
                continue

            valid = True

            for row in retained:

                available_at = row["features"][feature_name]["availableAt"]

                if available_at > row["predictionTime"]:
                    valid = False
                    break

            if valid:
                eligible.append(feature_name)

        feature_names = sorted(
            eligible,
            key=utf8_key
        )

    # -----------------------------------------------------
    # Sort IDs by UTF-8 bytes
    # -----------------------------------------------------

    train_ids = sorted(
        [
            row["id"]
            for row in retained
            if row["split"] == "TRAIN"
        ],
        key=utf8_key
    )

    eval_ids = sorted(
        [
            row["id"]
            for row in retained
            if row["split"] == "EVAL"
        ],
        key=utf8_key
    )

    # -----------------------------------------------------
    # Select best successful finite trial.
    #
    # Highest metric wins.
    # Exact metric tie -> smallest trialId.
    # -----------------------------------------------------

    eligible_trials = []

    for trial in trials:

        if (
            trial["status"] == "SUCCEEDED"
            and is_finite_number(trial["evalMetric"])
        ):
            eligible_trials.append(trial)

    if not eligible_trials:
        reasons = ["NO_SUCCESSFUL_TRIAL"]

    if reasons:
        reasons = sorted(set(reasons), key=utf8_key)

        return {
            "runId": run_id,
            "selectedTrialId": None,
            "trainRowIds": train_ids,
            "evalRowIds": eval_ids,
            "featureNames": feature_names,
            "datasetDigest": None,
            "reasonCodes": reasons,
        }

    best = eligible_trials[0]

    for trial in eligible_trials[1:]:

        if trial["evalMetric"] > best["evalMetric"]:
            best = trial

        elif (
            trial["evalMetric"] == best["evalMetric"]
            and trial["trialId"] < best["trialId"]
        ):
            best = trial

    digest = calculate_digest(
        train_ids,
        eval_ids,
        feature_names
    )

    return {
        "runId": run_id,
        "selectedTrialId": best["trialId"],
        "trainRowIds": train_ids,
        "evalRowIds": eval_ids,
        "featureNames": feature_names,
        "datasetDigest": digest,
        "reasonCodes": [],
    }


# ---------------------------------------------------------
# Evaluation phase
# ---------------------------------------------------------

def evaluate_phase(body):

    required = [
        "phase",
        "runId",
        "selectedTrialId",
        "datasetDigest",
        "metricFloor",
        "requiredSlices",
        "rows",
        "bytesProcessed",
        "maxBytes",
    ]

    if any(key not in body for key in required):
        return invalid_evaluation(body)

    if body.get("phase") != "evaluate":
        return invalid_evaluation(body)

    run_id = body["runId"]
    selected_trial = body["selectedTrialId"]
    digest = body["datasetDigest"]

    reasons = []

    # -----------------------------------------------------
    # Basic validation
    # -----------------------------------------------------

    if (
        not isinstance(run_id, str)
        or not run_id
        or len(run_id) > 128
    ):
        reasons.append("INVALID_INPUT")

    if not is_safe_int(selected_trial):
        reasons.append("INVALID_INPUT")

    if (
        not isinstance(digest, str)
        or len(digest) != 64
        or any(c not in "0123456789abcdef" for c in digest)
    ):
        reasons.append("INVALID_INPUT")

    metric_floor = body["metricFloor"]

    if not is_finite_number(metric_floor) or not 0 <= metric_floor <= 1:
        reasons.append("INVALID_INPUT")

    required_slices = body["requiredSlices"]

    if not isinstance(required_slices, dict):
        reasons.append("INVALID_INPUT")
    else:
        for name, floor in required_slices.items():
            if (
                not isinstance(name, str)
                or not name
                or not is_finite_number(floor)
                or not 0 <= floor <= 1
            ):
                reasons.append("INVALID_INPUT")

    bytes_processed = body["bytesProcessed"]
    max_bytes = body["maxBytes"]

    if not is_safe_int(bytes_processed):
        reasons.append("INVALID_INPUT")

    if not is_safe_int(max_bytes):
        reasons.append("INVALID_INPUT")

    rows = body["rows"]

    if not isinstance(rows, list):
        reasons.append("INVALID_INPUT")

    # -----------------------------------------------------
    # Lineage validation
    # -----------------------------------------------------

    stored = runs.get(run_id)

    lineage_ok = True

    if stored is None:
        lineage_ok = False

    else:
        stored_response = stored["response"]

        if stored_response["selectedTrialId"] is None:
         lineage_ok = False

        if stored_response["selectedTrialId"] != selected_trial:
         lineage_ok = False

        if stored_response["datasetDigest"] != digest:
         lineage_ok = False

        if stored_response["reasonCodes"]:
         lineage_ok = False

    if not lineage_ok:
        reasons.append("INVALID_LINEAGE")
    # -----------------------------------------------------
    # Byte limit
    # -----------------------------------------------------

    if (
        isinstance(bytes_processed, int)
        and not isinstance(bytes_processed, bool)
        and isinstance(max_bytes, int)
        and not isinstance(max_bytes, bool)
    ):
        if bytes_processed > max_bytes:
            reasons.append("BYTE_LIMIT")

    # -----------------------------------------------------
    # Test rows
    # -----------------------------------------------------

    valid_rows = True

    if isinstance(rows, list):

        if len(rows) == 0:
            valid_rows = False
            reasons.append("INVALID_TEST_ROW")

        else:

            for row in rows:

                if not isinstance(row, dict):
                    valid_rows = False
                    break

                label = row.get("label")
                prediction = row.get("prediction")
                slice_name = row.get("slice")

                if label not in (0, 1):
                    valid_rows = False
                    break

                if prediction not in (0, 1):
                    valid_rows = False
                    break

                if not isinstance(slice_name, str) or not slice_name:
                    valid_rows = False
                    break

            if not valid_rows:
                reasons.append("INVALID_TEST_ROW")

    else:
        valid_rows = False

    # -----------------------------------------------------
    # Defaults
    # -----------------------------------------------------

    test_metric = None
    slice_pass = False

    # -----------------------------------------------------
    # Only calculate metrics when EVERY test row is valid.
    # -----------------------------------------------------

    if valid_rows and len(rows) > 0:

        correct = sum(
            1
            for row in rows
            if row["label"] == row["prediction"]
        )

        test_metric = round(
            correct / len(rows),
            12
        )

        # Required slice checks.
        all_required_exist = True
        all_slices_pass = True

        for slice_name, floor in required_slices.items():

            slice_rows = [
                row
                for row in rows
                if row["slice"] == slice_name
            ]

            if not slice_rows:
                reasons.append(
                    f"MISSING_SLICE:{slice_name}"
                )
                all_required_exist = False
                all_slices_pass = False
                continue

            slice_correct = sum(
                1
                for row in slice_rows
                if row["label"] == row["prediction"]
            )

            slice_accuracy = round(
                slice_correct / len(slice_rows),
                12
            )

            if slice_accuracy < floor:
                reasons.append(
                    f"SLICE_FLOOR:{slice_name}"
                )
                all_slices_pass = False

        slice_pass = (
            all_required_exist
            and all_slices_pass
        )

        if test_metric < metric_floor:
            reasons.append("AGGREGATE_FLOOR")

    # -----------------------------------------------------
    # criticalSlicePass must be false for:
    # invalid input
    # invalid lineage
    # invalid rows
    # missing slice
    # failed slice
    # -----------------------------------------------------

    if reasons:
        slice_pass = False

    reasons = sorted(
        set(reasons),
        key=utf8_key
    )

    decision = "admit" if not reasons else "reject"

    return {
        "runId": run_id,
        "selectedTrialId": selected_trial,
        "datasetDigest": digest,
        "testMetric": test_metric,
        "criticalSlicePass": slice_pass,
        "decision": decision,
        "bytesProcessed": bytes_processed,
        "reasonCodes": reasons,
    }


def invalid_evaluation(body):

    run_id = body.get("runId", "")
    selected_trial = body.get("selectedTrialId")
    digest = body.get("datasetDigest")

    return {
        "runId": run_id,
        "selectedTrialId": selected_trial,
        "datasetDigest": digest,
        "testMetric": None,
        "criticalSlicePass": False,
        "decision": "reject",
        "bytesProcessed": body.get("bytesProcessed"),
        "reasonCodes": ["INVALID_INPUT"],
    }


# ---------------------------------------------------------
# POST /bqml
# ---------------------------------------------------------

@app.post("/bqml")
async def bqml(request: Request):

    try:
        body = await request.json()
    except Exception:
        return JSONResponse(
            status_code=400,
            content={"error": "INVALID_INPUT"}
        )

    if not isinstance(body, dict):
        return JSONResponse(
            status_code=400,
            content={"error": "INVALID_INPUT"}
        )

    phase = body.get("phase")

    # Unknown or missing phase:
    # exactly {"error":"INVALID_INPUT"}
    if phase not in ("select", "evaluate"):
        return JSONResponse(
            status_code=400,
            content={"error": "INVALID_INPUT"}
        )

    # -----------------------------------------------------
    # Selection
    # -----------------------------------------------------

    if phase == "select":

        run_id = body.get("runId")

        # If a run already exists, compare the complete input.
        if isinstance(run_id, str) and run_id in runs:

            stored = runs[run_id]

            if stored["selection_input"] == body:
                return JSONResponse(
                    status_code=200,
                    content=stored["response"]
                )

            return JSONResponse(
                status_code=409,
                content={"error": "RUN_ID_CONFLICT"}
            )

        response = select_phase(body)

        # Persist the COMPLETE selection response/input.
        runs[run_id] = {
            "selection_input": body,
            "response": response,
        }

        return JSONResponse(
            status_code=200,
            content=response
        )

    # -----------------------------------------------------
    # Evaluation
    # -----------------------------------------------------

    response = evaluate_phase(body)

    return JSONResponse(
        status_code=200,
        content=response
    )


# ---------------------------------------------------------
# Health check
# ---------------------------------------------------------

@app.get("/")
def root():
    return {"status": "ok"}

