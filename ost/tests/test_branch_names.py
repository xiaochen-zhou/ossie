# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.

import json

import duckdb
import pytest

from ossie.models import OssieDataset, OssieSemanticModel
from ossie_ost.expander import Catalog, expand, source_table_names
from ossie_ost.lowering import lower


def dataset(name, source):
    return {
        "name": name,
        "source": source,
        "fields": [{"name": col, "expression": {"sql": col}} for col in ("id", "v")],
        "metrics": [{"name": "total", "expression": {"sql": "SUM(v)"}}],
        "primary_key": ["id"],
    }


def execute(db, datasets, query, relationships=None):
    model = OssieSemanticModel.model_validate(
        {"version": "0.3.0.dev0", "name": "m", "datasets": datasets, "relationships": relationships}
    )
    result = lower(model, json.dumps(query))
    sql = expand(result.sql, Catalog({"m": result.model}, {}), generated=True)
    return db.execute(sql).fetchall()


@pytest.mark.parametrize(
    ("source", "total"),
    [
        ("b_A", 91),
        ('SELECT * FROM "B_A"', 91),
        ("main.b_a", 91),
        ("SELECT * FROM b_a UNION ALL SELECT * FROM b_a_2", 110),
    ],
)
def test_branch_does_not_shadow_another_home_source(source, total):
    datasets = [dataset("A", "orig"), dataset("b", source)]
    # Both the first branch and the physical table expose v. Reading the
    # wrong one still succeeds and silently repeats the first total.
    query = {"metrics": [{"metric": "A.total", "alias": "v"}, "b.total"]}
    with duckdb.connect() as db:
        db.execute("CREATE TABLE orig AS SELECT 1 id, 7 v")
        db.execute("CREATE TABLE b_a AS SELECT 1 id, 91 v")
        db.execute("CREATE TABLE b_a_2 AS SELECT 2 id, 19 v")
        assert execute(db, datasets, query) == [(7, total)]
        assert execute(db, datasets, {"metrics": query["metrics"][::-1]}) == [(total, 7)]


def test_branch_names_avoid_join_sources_and_each_other():
    datasets = [dataset("a", "sales"), dataset("a_2", "returns"), dataset("d", "b_a")]
    relationships = [
        {"name": f"{name}_d", "from": name, "to": "d", "from_columns": ["id"], "to_columns": ["id"]} for name in ("a", "a_2")
    ]
    query = {"dimensions": ["d.id"], "metrics": ["a.total", "a_2.total"]}
    with duckdb.connect() as db:
        db.execute("CREATE TABLE sales AS SELECT 1 id, 7 v")
        db.execute("CREATE TABLE returns AS SELECT 2 id, 91 v")
        db.execute("CREATE TABLE b_a AS SELECT * FROM (VALUES (1, 0), (2, 0)) t(id, v)")
        rows = execute(db, datasets, query, relationships)
        assert len(rows) == 2
        assert set(rows) == {(1, 7, None), (2, None, 91)}


def test_only_unqualified_source_tables_can_be_shadowed():
    def names(source):
        return source_table_names(OssieDataset(name="d", source=source))

    assert names({"kind": "table", "identifier": ["B_a"]}) == {"b_a"}
    assert names({"kind": "table", "identifier": ["main", "B_a"]}) == set()
    assert names("SELECT 'FROM b_a' FROM main.b_a JOIN B_b ON TRUE") == {"b_b"}


def test_repeated_measure_is_evaluated_once_per_branch():
    sales = dataset("sales", "SELECT 1 id, 350 v UNION ALL SELECT 2, 300")
    refunds = dataset("refunds", "SELECT 1 id, 25 v UNION ALL SELECT 3, 10")
    refunds["metrics"].append({"name": "n", "expression": {"sql": "COUNT(*)"}})
    regions = dataset("regions", "SELECT 1 id, 'EAST' v UNION ALL SELECT 2, 'WEST' UNION ALL SELECT 3, 'NORTH'")
    net = "COALESCE(AGG(sales.total), 0) - COALESCE(AGG(refunds.total), 0)"
    model = OssieSemanticModel.model_validate(
        {
            "name": "m",
            "datasets": [sales, refunds, regions],
            "relationships": [
                {"name": f"{name}_region", "from": name, "to": "regions", "from_columns": ["id"], "to_columns": ["id"]}
                for name in ("sales", "refunds")
            ],
            "metrics": [{"name": "net", "expression": {"sql": net}}],
        }
    )
    metrics = [
        {"metric": "sales.total", "alias": "gross"},
        "refunds.total",
        "net",
        "refunds.n",
        {"metric": "refunds.n", "alias": "qty"},
    ]
    result = lower(model, json.dumps({"dimensions": ["regions.v"], "metrics": metrics}))
    for name in ("sales.total", "refunds.total", "refunds.n"):
        assert result.sql.count(f"AGG({name})") == 1
    sql = expand(result.sql, Catalog({"m": result.model}, {}), generated=True)
    with duckdb.connect() as db:
        rows = db.execute(sql)
        assert [col[0] for col in rows.description] == ["v", "gross", "total", "net", "n", "qty"]
        assert sorted(rows.fetchall()) == [
            ("EAST", 350, 25, 325, 1, 1),
            ("NORTH", None, 10, -10, 1, 1),
            ("WEST", 300, None, 300, 0, 0),
        ]


@pytest.mark.parametrize(
    "expression",
    [
        {"sql": "SUM(RANDOM())"},
        {"nonportable_dialects": [{"dialect": "ANSI_SQL", "expression": "SUM(v)"}]},
    ],
)
def test_volatile_or_vendor_measure_keeps_each_call(expression):
    sales = dataset("sales", "raw_sales")
    sales["metrics"][0]["expression"] = expression
    model = OssieSemanticModel.model_validate({"name": "m", "datasets": [sales, dataset("refunds", "raw_refunds")]})
    result = lower(model, '{"metrics":["sales.total", "sales.total", "refunds.total"]}')
    assert result.sql.count("AGG(sales.total)") == 2
