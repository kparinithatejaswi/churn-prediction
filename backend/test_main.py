import os
import sqlite3

from fastapi.testclient import TestClient

import main


def test_api_flow_uses_demo_database_and_imports_csv(tmp_path, monkeypatch):
    monkeypatch.setenv("CHURN_DB_PATH", str(tmp_path / "test.sqlite3"))
    with TestClient(main.app) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        assert health.json()["customer_count"] == 200

        dashboard = client.get("/api/dashboard").json()
        assert dashboard["total_customers"] == 200
        assert {item["name"] for item in dashboard["risk_distribution"]} == {
            "high", "medium", "low", "unavailable",
        }
        assert "revenue_at_risk" in dashboard

        page = client.get("/api/predictions", params={"risk": "high", "page": 1, "page_size": 5}).json()
        assert len(page["customers"]) <= 5
        assert all(item["risk_level"] == "high" for item in page["customers"])
        assert all("lifetime_value" in item and "email" in item for item in page["customers"])

        detail = client.get("/api/customers/CUST-0001")
        assert detail.status_code == 200
        assert detail.json()["explanation"]

        csv_content = (
            "customer_id,tenure_months,monthly_spend,total_orders,days_since_last_purchase,churned\n"
            "IMPORTED-1,2,55.5,1,95,yes\n"
        )
        imported = client.post("/api/upload", files={"file": ("customers.csv", csv_content, "text/csv")})
        assert imported.status_code == 200
        assert imported.json()["imported_count"] == 1
        assert imported.json()["trained"] is True
        assert imported.json()["status"] == "trained"
        assert "ANN retrained" in imported.json()["message"]
        imported_customer = client.get("/api/customers/IMPORTED-1").json()
        assert imported_customer["churned"] == 1
        assert imported_customer["churn_label_present"] is True

        model_data = client.get("/api/models").json()
        assert model_data["models"]
        assert model_data["trained"] is True
        assert model_data["status"] == "trained"
        assert model_data["training"]["status"] == "trained"
        assert model_data["training"]["labeled_count"] == 201
        assert model_data["training"]["test_count"] > 0
        assert set(model_data["training"]["feature_fields"]) == {
            "tenure_months", "monthly_spend", "total_orders", "days_since_last_purchase",
            "support_tickets", *main.ADDITIONAL_FEATURES, "payment_method", "subscription_type",
        }
        assert [model["type"] for model in model_data["models"]] == ["ann"]
        assert model_data["algorithm"] == "ann"
        assert len(model_data["training_history"]) >= 1
        assert all(
            {"epoch", "training_loss", "validation_loss", "training_accuracy", "validation_accuracy"} <= set(row)
            for row in model_data["training_history"]
        )
        assert all(
            all(field in model for field in ("name", "accuracy", "precision", "recall", "f1_score", "roc_auc"))
            for model in model_data["models"]
        )
        ann_model = model_data["models"][0]
        assert ann_model["accuracy"] is not None
        assert ann_model["confusion_matrix"] is not None
        assert ann_model["roc_curve"] is not None
        assert ann_model["training_time_ms"] > 0
        assert ann_model["prediction_time_ms"] > 0
        assert "sigmoid" in str(model_data["architecture"][-1]).lower()
        selected_roc = ann_model["roc_curve"]
        assert selected_roc["false_positive_rate"][0] == 0
        assert selected_roc["true_positive_rate"][-1] == 1
        imported_predictions = client.get(
            "/api/predictions", params={"search": "IMPORTED-1"},
        ).json()["customers"]
        assert imported_predictions[0]["prediction_method"] == "ann"
        assert 0 <= imported_predictions[0]["churn_probability"] <= 1

        unlabeled_csv = (
            "customer_id,tenure_months,monthly_spend,total_orders,days_since_last_purchase\n"
            "UNLABELED-1,4,22,2,80\n"
        )
        unlabeled = client.post(
            "/api/upload", files={"file": ("unlabeled.csv", unlabeled_csv, "text/csv")},
        )
        assert unlabeled.status_code == 200
        assert unlabeled.json()["trained"] is True
        assert unlabeled.json()["status"] == "trained"
        assert "saved ANN reused" in unlabeled.json()["message"]
        unlabeled_customer = client.get("/api/customers/UNLABELED-1").json()
        assert unlabeled_customer["churned"] is None
        assert unlabeled_customer["churn_label_present"] is False
        assert client.get("/api/models").json()["training"]["labeled_count"] == 201
        assert client.get(
            "/api/predictions", params={"search": "UNLABELED-1"},
        ).json()["customers"][0]["prediction_method"] == "ann"

        explain_data = client.get("/api/explainability").json()
        assert explain_data["features"]
        assert all(
            all(field in feature for field in ("feature", "importance", "direction"))
            for feature in explain_data["features"]
        )
        assert explain_data["method"] == "permutation_shapley_values"
        assert {feature["feature"] for feature in explain_data["features"]} == set(
            model_data["training"]["feature_fields"]
        )
        individual = client.get("/api/customers/CUST-0001/explainability").json()
        assert individual["method"] == "permutation_shapley_values"
        assert individual["effects"]
        assert abs(sum(item["contribution"] for item in individual["effects"]) -
                   (individual["prediction"] - individual["expected_value"])) < 0.02
        answer = client.post("/api/explainability/ask", json={
            "question": "Why is CUST-0001 at risk?",
        })
        assert answer.status_code == 200
        assert "CUST-0001" in answer.json()["answer"]
        recommendation_data = client.get("/api/recommendations").json()
        assert recommendation_data["summary"]["customers_needing_attention"] >= 0
        assert recommendation_data["recommendations"]
        exported = client.get("/api/export")
        assert "text/csv" in exported.headers["content-type"]
        assert set(main.ADDITIONAL_FEATURES) <= set(exported.text.splitlines()[0].split(","))


def test_csv_validation_errors_are_clear(tmp_path, monkeypatch):
    monkeypatch.setenv("CHURN_DB_PATH", str(tmp_path / "test.sqlite3"))
    with TestClient(main.app) as client:
        bad = client.post(
            "/api/upload",
            files={"file": ("customers.csv", "customer_id,name\nC1,Ada\n", "text/csv")},
        )
        assert bad.status_code == 422
        assert "at least three predictive fields" in bad.json()["detail"]

        wrong_extension = client.post(
            "/api/upload",
            files={"file": ("customers.txt", "a,b\n1,2\n", "text/plain")},
        )
        assert wrong_extension.status_code == 415


def test_prediction_list_filters_sorting_and_default_shape(tmp_path, monkeypatch):
    monkeypatch.setenv("CHURN_DB_PATH", str(tmp_path / "prediction-filters.sqlite3"))
    with TestClient(main.app) as client:
        for customer in (
            {
                "customer_id": "FILTER-A",
                "subscription_type": "Basic",
                "monthly_spend": 25,
                "churned": 0,
            },
            {
                "customer_id": "FILTER-B",
                "subscription_type": "Basic",
                "monthly_spend": 75,
                "churned": 1,
            },
            {
                "customer_id": "FILTER-C",
                "subscription_type": "Premium",
                "monthly_spend": 50,
            },
        ):
            customer.update({
                "tenure_months": 10,
                "total_orders": 5,
                "days_since_last_purchase": 20,
                "support_tickets": 0,
            })
            assert client.post("/api/customers", json=customer).status_code == 201

        default_page = client.get("/api/predictions", params={"search": "FILTER-"}).json()
        assert set(default_page) == {
            "customers", "items", "total", "page", "page_size", "total_pages", "filters",
        }
        assert default_page["filters"] == {"risk": "all", "search": "FILTER-"}
        assert [item["customer_id"] for item in default_page["customers"]] == [
            "FILTER-A", "FILTER-B", "FILTER-C",
        ]

        filtered = client.get("/api/predictions", params={
            "search": "FILTER-",
            "membership": "Basic",
            "churn_status": "active",
            "min_monthly_spend": 20,
            "max_monthly_spend": 80,
            "sort_by": "monthly_spend",
            "order": "desc",
        }).json()
        assert [item["customer_id"] for item in filtered["customers"]] == ["FILTER-A"]
        assert filtered["total"] == 1

        subscription_alias = client.get("/api/predictions", params={
            "search": "FILTER-",
            "subscription_type": "Premium",
            "churn_status": "unlabeled",
        }).json()
        assert [item["customer_id"] for item in subscription_alias["customers"]] == ["FILTER-C"]
        churned = client.get(
            "/api/predictions", params={"search": "FILTER-", "churn_status": "churned"},
        ).json()
        assert [item["customer_id"] for item in churned["customers"]] == ["FILTER-B"]
        spends = client.get("/api/predictions", params={
            "search": "FILTER-", "sort_by": "monthly_spend", "order": "desc",
        }).json()["customers"]
        assert [item["customer_id"] for item in spends] == [
            "FILTER-B", "FILTER-C", "FILTER-A",
        ]
        assert client.get("/api/predictions", params={
            "search": "FILTER-",
            "min_monthly_spend": 100, "max_monthly_spend": 50,
        }).status_code == 422
        assert client.get(
            "/api/predictions", params={"sort_by": "updated_at"},
        ).status_code == 422


def test_ann_performance_training_and_kmeans_segments(tmp_path, monkeypatch):
    monkeypatch.setenv("CHURN_DB_PATH", str(tmp_path / "model-comparison.sqlite3"))
    with TestClient(main.app) as client:
        comparison = client.get("/api/models").json()
        assert [model["type"] for model in comparison["models"]] == ["ann"]
        assert comparison["algorithm"] == "ann"
        assert comparison["architecture"][-1]["activation"] == "Sigmoid"
        prediction = client.get(
            "/api/predictions", params={"search": "CUST-0001"},
        ).json()["customers"][0]
        assert prediction["prediction_method"] == "ann"
        assert 0 <= prediction["churn_probability"] <= 1
        assert client.get("/api/models/selection").status_code == 404
        assert client.post("/api/models/select", json={"model_type": "ann"}).status_code == 404
        trained_again = client.post("/api/models/train", json={
            "test_size": 0.3,
            "max_epochs": 60,
            "patience": 8,
            "feature_fields": ["tenure_months", "monthly_spend", "days_since_last_purchase"],
        })
        assert trained_again.status_code == 200
        assert trained_again.json()["training"]["training_config"]["test_size"] == 0.3
        assert trained_again.json()["training"]["feature_fields"] == [
            "tenure_months", "monthly_spend", "days_since_last_purchase",
        ]
        assert client.post("/api/models/train", json={
            "feature_fields": ["not_a_customer_feature"],
        }).status_code == 422

        segments_response = client.get("/api/segments", params={"clusters": 4})
        assert segments_response.status_code == 200
        segments = segments_response.json()
        assert segments["method"] == "kmeans"
        assert segments["feature_fields"] == list(main.BEHAVIORAL_SEGMENT_FEATURES)
        assert segments["customer_count"] == 200
        assert len(segments["customers"]) == 200
        assert 2 <= len(segments["clusters"]) <= 4
        assert sum(cluster["customer_count"] for cluster in segments["clusters"]) == 200
        assert all(
            set(cluster["centroid"]) == set(main.BEHAVIORAL_SEGMENT_FEATURES)
            for cluster in segments["clusters"]
        )
        assert all(cluster["labeled_customers"] <= cluster["customer_count"] for cluster in segments["clusters"])
        assert all(
            cluster["churn_rate"] is None if cluster["labeled_customers"] == 0
            else 0 <= cluster["churn_rate"] <= 1
            for cluster in segments["clusters"]
        )
        assert client.get("/api/segments", params={"clusters": 1}).status_code == 422


def test_ann_artifact_reloads_and_batch_predictions_are_not_persisted(tmp_path, monkeypatch):
    database_path = tmp_path / "ann-persistence.sqlite3"
    monkeypatch.setenv("CHURN_DB_PATH", str(database_path))
    csv_content = (
        "customer_id,tenure_months,monthly_spend,total_orders,days_since_last_purchase,support_tickets\n"
        "BATCH-1,2,55,1,95,2\n"
        "BATCH-2,24,120,14,10,0\n"
    )
    with TestClient(main.app) as client:
        initial = client.get("/api/models").json()
        assert initial["trained"] is True
        assert initial["training"]["artifact_reused"] is False
        artifact_path = main._model_artifact_path()
        assert os.path.exists(artifact_path)

        batch = client.post(
            "/api/predictions/batch",
            files={"file": ("batch.csv", csv_content, "text/csv")},
        )
        assert batch.status_code == 200
        result = batch.json()
        assert result["model"] == "ann"
        assert result["count"] == 2
        assert all(item["prediction_method"] == "ann" for item in result["predictions"])
        assert sum(result["risk_distribution"].values()) == 2
        assert client.get("/api/health").json()["customer_count"] == 200

    with TestClient(main.app) as restarted_client:
        reloaded = restarted_client.get("/api/models").json()
        assert reloaded["trained"] is True
        assert reloaded["training"]["artifact_reused"] is True
        assert reloaded["training_history"] == initial["training_history"]


def test_customer_crud_validates_and_persists_changes(tmp_path, monkeypatch):
    monkeypatch.setenv("CHURN_DB_PATH", str(tmp_path / "customers.sqlite3"))
    with TestClient(main.app) as client:
        created = client.post("/api/customers", json={
            "customer_id": "CRUD-1",
            "name": "  Alex Customer  ",
            "tenure_months": 8,
            "monthly_spend": 45.5,
            "total_orders": 3,
            "days_since_last_purchase": 20,
            "support_tickets": 1,
        })
        assert created.status_code == 201
        assert created.json()["name"] == "Alex Customer"
        assert created.json()["churn_label_present"] is False
        assert client.post("/api/customers", json={"customer_id": "CRUD-1"}).status_code == 409
        assert client.post(
            "/api/customers", json={"customer_id": "INVALID-1", "monthly_spend": -2},
        ).status_code == 422

        updated = client.put("/api/customers/CRUD-1", json={
            "monthly_spend": 60,
            "support_tickets": 4,
            "churned": 1,
        })
        assert updated.status_code == 200
        assert updated.json()["monthly_spend"] == 60
        assert updated.json()["support_tickets"] == 4
        assert updated.json()["churned"] == 1
        assert updated.json()["churn_label_present"] is True
        assert client.put("/api/customers/CRUD-1", json={}).status_code == 422
        assert client.put(
            "/api/customers/CRUD-1", json={"region": None},
        ).status_code == 422

        assert client.delete("/api/customers/CRUD-1").status_code == 204
        assert client.get("/api/customers/CRUD-1").status_code == 404
        assert client.delete("/api/customers/CRUD-1").status_code == 404


def test_individual_prediction_does_not_persist_changed_fields(tmp_path, monkeypatch):
    monkeypatch.setenv("CHURN_DB_PATH", str(tmp_path / "predictions.sqlite3"))
    with TestClient(main.app) as client:
        client.post("/api/customers", json={
            "customer_id": "PREDICT-1",
            "tenure_months": 30,
            "monthly_spend": 50,
            "total_orders": 20,
            "days_since_last_purchase": 2,
            "support_tickets": 0,
        })
        prediction = client.post("/api/customers/PREDICT-1/predict", json={
            "days_since_last_purchase": 110,
            "support_tickets": 6,
        })
        assert prediction.status_code == 200
        assert prediction.json()["days_since_last_purchase"] == 110
        assert prediction.json()["support_tickets"] == 6
        assert prediction.json()["persisted"] is False
        persisted = client.get("/api/customers/PREDICT-1").json()
        assert persisted["days_since_last_purchase"] == 2
        assert persisted["support_tickets"] == 0
        assert persisted["churn_probability"] != prediction.json()["churn_probability"]
        unchanged_prediction = client.post("/api/customers/PREDICT-1/predict")
        assert unchanged_prediction.status_code == 200
        assert unchanged_prediction.json()["churn_probability"] == persisted["churn_probability"]


def test_retention_recommendation_status_is_persisted(tmp_path, monkeypatch):
    database_path = tmp_path / "recommendation-status.sqlite3"
    monkeypatch.setenv("CHURN_DB_PATH", str(database_path))
    with TestClient(main.app) as client:
        created = client.post("/api/customers", json={
            "customer_id": "RETENTION-1",
            "days_since_last_purchase": 60,
            "total_orders": 2,
            "tenure_months": 4,
        })
        assert created.status_code == 201
        statuses = client.get(
            "/api/customers/RETENTION-1/recommendation-status",
        ).json()["statuses"]
        action = statuses[0]["action"]
        assert statuses[0]["status"] == "pending"

        saved = client.put(
            "/api/customers/RETENTION-1/recommendation-status",
            json={"action": action, "status": "completed"},
        )
        assert saved.status_code == 200
        assert saved.json()["status"] == "completed"
        assert client.get(
            "/api/customers/RETENTION-1/recommendation-status",
        ).json()["statuses"][0]["status"] == "completed"
        assert client.put(
            "/api/customers/RETENTION-1/recommendation-status",
            json={"action": action, "status": "unknown"},
        ).status_code == 422
    with TestClient(main.app) as restarted_client:
        persisted = restarted_client.get(
            "/api/customers/RETENTION-1/recommendation-status",
        ).json()["statuses"]
        assert persisted[0]["status"] == "completed"


def test_single_class_is_explicitly_untrained(tmp_path, monkeypatch):
    database_path = tmp_path / "single-class.sqlite3"
    monkeypatch.setenv("CHURN_DB_PATH", str(database_path))
    with sqlite3.connect(database_path) as connection:
        connection.executescript(main.SCHEMA)
        connection.executemany(
            """INSERT INTO customers (
                customer_id,name,age,gender,region,tenure_months,monthly_spend,total_orders,
                days_since_last_purchase,support_tickets,payment_method,subscription_type,churned,
                churn_label_present,updated_at
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            [
                (f"ONLY-ACTIVE-{i}", f"Customer {i}", 30, "Unknown", "West", 12, 50, 5,
                 20, 0, "Card", "Basic", 0, 1, "2026-01-01T00:00:00+00:00")
                for i in range(12)
            ],
        )

    with TestClient(main.app) as client:
        model_data = client.get("/api/models").json()
        assert model_data["training"]["status"] == "untrained"
        assert model_data["trained"] is False
        assert model_data["status"] == "untrained"
        assert model_data["unavailable_reason"]
        assert "both churn classes" in model_data["training"]["unavailable_reason"]
        for model in model_data["models"]:
            assert all(model[field] is None for field in ("accuracy", "precision", "recall", "f1_score", "roc_auc"))
        prediction = client.get(
            "/api/predictions", params={"search": "ONLY-ACTIVE-0"},
        ).json()["customers"][0]
        assert prediction["prediction_method"] is None
        assert prediction["churn_probability"] is None
        assert prediction["risk"] == "unavailable"
        assert client.post("/api/customers/ONLY-ACTIVE-0/predict").status_code == 409
        assert client.get("/api/explainability").json()["features"] == []
        assert client.get("/api/recommendations").json()["available"] is False
        assert client.get("/api/customers/ONLY-ACTIVE-0").json()["explanation"] == []


def test_training_features_exclude_identity_and_demographics():
    features = main._feature_row({
        "customer_id": "CUST-42",
        "name": "Example Person",
        "email": "person@example.com",
        "age": 45,
        "gender": "Female",
        "region": "North",
        "tenure_months": 4,
        "monthly_spend": 99,
        "total_orders": 3,
        "days_since_last_purchase": 30,
        "support_tickets": 1,
        "payment_method": "Card",
        "subscription_type": "Basic",
    })
    assert set(features) == {
        "tenure_months", "monthly_spend", "total_orders", "days_since_last_purchase",
        "support_tickets", *main.ADDITIONAL_FEATURES, "payment_method", "subscription_type",
    }


def test_auc_is_undefined_for_single_class_evaluation():
    assert main._roc_auc([1, 1], [0.2, 0.8]) is None


def test_risk_thresholds_are_persisted_and_validate_order(tmp_path, monkeypatch):
    database_path = tmp_path / "thresholds.sqlite3"
    monkeypatch.setenv("CHURN_DB_PATH", str(database_path))
    with TestClient(main.app) as client:
        updated = client.put("/api/risk-thresholds", json={"low_max": 0.3, "high_min": 0.8})
        assert updated.status_code == 200
        assert updated.json() == {"low_max": 0.3, "high_min": 0.8}
        assert client.get("/api/risk-thresholds").json() == updated.json()
        assert client.put(
            "/api/risk-thresholds", json={"low_max": 0.8, "high_min": 0.7},
        ).status_code == 422
        assert client.put(
            "/api/risk-thresholds", json={"low_max": 0.3, "high_min": 0.3},
        ).status_code == 422
    with TestClient(main.app) as restarted_client:
        assert restarted_client.get("/api/risk-thresholds").json() == {
            "low_max": 0.3, "high_min": 0.8,
        }


def test_dataset_switching_preserves_separate_customer_sets(tmp_path, monkeypatch):
    monkeypatch.setenv("CHURN_DB_PATH", str(tmp_path / "datasets.sqlite3"))
    with TestClient(main.app) as client:
        listing = client.get("/api/datasets").json()
        assert len([item for item in listing["datasets"] if item["source"] == "sample"]) == 3
        downloaded = client.get("/api/datasets/samples/sample_ecommerce_500/download")
        assert downloaded.status_code == 200
        assert len(downloaded.text.splitlines()) == 501
        assert client.post("/api/datasets/activate", json={
            "dataset_id": "sample_ecommerce_500",
        }).status_code == 400
        activated = client.post("/api/datasets/activate", json={
            "dataset_id": "sample_ecommerce_500", "confirm_replace": True,
        })
        assert activated.status_code == 200
        assert activated.json()["customer_count"] == 500
        assert client.get("/api/health").json()["active_dataset"] == "sample_ecommerce_500"
        assert client.get("/api/customers/CUST-0001").status_code == 404
        assert client.get(
            "/api/customers/SAMPLE_ECOMMERCE_500-00001",
        ).status_code == 200
        restored = client.post("/api/datasets/activate", json={
            "dataset_id": "dataset_default", "confirm_replace": True,
        })
        assert restored.json()["customer_count"] == 200
        assert client.get("/api/customers/CUST-0001").status_code == 200


def test_dataset_preview_and_extended_features_validate_before_import(tmp_path, monkeypatch):
    monkeypatch.setenv("CHURN_DB_PATH", str(tmp_path / "preview.sqlite3"))
    csv_content = (
        "customer_id,tenure_months,monthly_spend,total_orders,days_since_last_purchase,"
        "cart_abandonment_rate,satisfaction_score,churned\n"
        "PREVIEW-1,4,1250.5,3,44,0.35,4.2,yes\n"
    )
    with TestClient(main.app) as client:
        preview = client.post(
            "/api/datasets/preview",
            files={"file": ("customers.csv", csv_content, "text/csv")},
        )
        assert preview.status_code == 200
        assert preview.json()["row_count"] == 1
        assert preview.json()["quality"]["labeled_count"] == 1
        assert preview.json()["preview"][0]["cart_abandonment_rate"] == 0.35
        assert client.get("/api/health").json()["customer_count"] == 200
        invalid = client.post("/api/datasets/preview", files={
            "file": (
                "customers.csv",
                csv_content.replace("0.35,4.2", "1.5,4.2"),
                "text/csv",
            ),
        })
        assert invalid.status_code == 422
        imported = client.post(
            "/api/upload",
            files={"file": ("customers.csv", csv_content, "text/csv")},
        )
        assert imported.status_code == 200
        saved = client.get("/api/customers/PREVIEW-1").json()
        assert saved["average_order_value"] == 0
        assert saved["satisfaction_score"] == 4.2


def test_legacy_database_migration_preserves_existing_customer_data(tmp_path, monkeypatch):
    database_path = tmp_path / "legacy.sqlite3"
    monkeypatch.setenv("CHURN_DB_PATH", str(database_path))
    with sqlite3.connect(database_path) as connection:
        connection.execute(
            """CREATE TABLE customers (
                customer_id TEXT PRIMARY KEY, name TEXT NOT NULL, age INTEGER NOT NULL,
                gender TEXT NOT NULL, region TEXT NOT NULL, tenure_months REAL NOT NULL,
                monthly_spend REAL NOT NULL, total_orders INTEGER NOT NULL,
                days_since_last_purchase REAL NOT NULL, support_tickets INTEGER NOT NULL,
                payment_method TEXT NOT NULL, subscription_type TEXT NOT NULL,
                churned INTEGER NOT NULL, updated_at TEXT NOT NULL
            )""",
        )
        connection.execute(
            """INSERT INTO customers VALUES
               ('LEGACY-1','Legacy Customer',42,'Unknown','West',14,78.9,6,21,1,
                'Card','Basic',0,'2026-01-01T00:00:00+00:00')""",
        )
    with TestClient(main.app) as client:
        customer = client.get("/api/customers/LEGACY-1")
        assert customer.status_code == 200
        assert customer.json()["monthly_spend"] == 78.9
        assert customer.json()["churn_label_present"] is False
        assert customer.json()["average_order_value"] == 0
        assert customer.json()["satisfaction_score"] == 3
        assert client.get("/api/health").json()["customer_count"] == 1
