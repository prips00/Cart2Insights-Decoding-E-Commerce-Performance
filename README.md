# 🛒 Cart2Insights – Decoding E-Commerce Performance

End-to-end e-commerce analytics project: **Python · Pandas · MySQL · SQL · Statistics · Streamlit**.
Raw CSVs → quality checks → cleaning → MySQL → feature engineering → EDA → hypothesis tests → interactive dashboard → business insights.

> **Dataset:** the 9-table Cart2Insights dataset (Olist-style schema: customers, geolocation, order_items, order_payments, order_reviews, orders, products, sellers, category translation). Put the CSV files in `data/raw/`. If your file names differ, edit `RAW_FILES` in `src/common.py`. *(Raw data is git-ignored – do not upload large datasets.)*

---

## 1. Business problem
Orders, products, sellers, payments, deliveries and reviews live in separate tables, which hides the big picture. This project joins them and answers:

* How are sales and revenue evolving? Which categories, products, states drive them?
* Who are our customers – how many come back?
* Which sellers perform best (revenue *and* rating)?
* How fast do we deliver, how often are we late, and does it hurt satisfaction?
* Do payment method, category or delivery status significantly relate to outcomes?

## 2. Project structure
```
cart2insights/
├── data/raw/ , data/cleaned/        # CSVs (git-ignored)
├── notebooks/
│   ├── 01_data_understanding.ipynb  # tables, data dictionary, ER diagram
│   ├── 02_data_quality_analysis.ipynb
│   ├── 03_data_cleaning.ipynb       # -> data/cleaned/*.csv
│   ├── 04_sql_analysis.ipynb        # create DB, load, verify, 13 SQL analyses
│   ├── 05_feature_engineering.ipynb # order / customer / seller features -> SQL
│   ├── 06_eda.ipynb                 # uni/bi/multivariate, trend, correlation, distribution
│   └── 07_statistical_analysis.ipynb# t-test, ANOVA, chi-square
├── streamlit/  app.py  database.py  queries.py  utils.py
├── sql/        schema.sql  analysis_queries.sql
├── src/common.py                    # paths, file mapping, DB engine helpers
├── docs/ , reports/                 # data dictionary, DQ report, cleaning log, figures
├── requirements.txt  .env.example  .gitignore
```

## 3. ER diagram
```mermaid
erDiagram
    CUSTOMERS ||--o{ ORDERS : places
    ORDERS ||--|{ ORDER_ITEMS : contains
    ORDERS ||--o{ ORDER_PAYMENTS : "paid by"
    ORDERS ||--o{ ORDER_REVIEWS : receives
    PRODUCTS ||--o{ ORDER_ITEMS : "sold as"
    SELLERS ||--o{ ORDER_ITEMS : fulfils
    CATEGORY_TRANSLATION ||--o{ PRODUCTS : classifies
    GEOLOCATION ||..o{ CUSTOMERS : "zip prefix (logical)"
    GEOLOCATION ||..o{ SELLERS : "zip prefix (logical)"

    CUSTOMERS { char customer_id PK
                char customer_unique_id
                varchar zip_code_prefix
                varchar city
                char state }
    ORDERS { char order_id PK
             char customer_id FK
             varchar order_status
             datetime purchase_ts
             datetime delivered_customer_date
             datetime estimated_delivery_date }
    ORDER_ITEMS { char order_id PK_FK
                  int order_item_id PK
                  char product_id FK
                  char seller_id FK
                  decimal price
                  decimal freight_value }
    ORDER_PAYMENTS { char order_id PK_FK
                     int payment_sequential PK
                     varchar payment_type
                     decimal payment_value }
    ORDER_REVIEWS { char review_id PK
                    char order_id PK_FK
                    tinyint review_score }
    PRODUCTS { char product_id PK
               varchar product_category_name FK }
    SELLERS { char seller_id PK
              varchar seller_state }
    CATEGORY_TRANSLATION { varchar product_category_name PK
                           varchar product_category_name_english }
    GEOLOCATION { varchar zip_code_prefix PK
                  double lat
                  double lng }
```
Key design decisions: `review_id` is not unique → composite PK `(review_id, order_id)`; `customer_id` is per-order → people are identified with `customer_unique_id`; geolocation is aggregated to one row per zip prefix and linked only logically (some zips are missing there).

## 4. Setup & run
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env            # then edit DB_USER / DB_PASSWORD / DB_HOST / DB_NAME  (MySQL 8+ required)
# copy the 9 CSV files into data/raw/

jupyter lab                     # run notebooks 01 → 07 in order (03, 04, 05 create the data & tables the dashboard needs)
streamlit run streamlit/app.py  # run from the project root
```
Credentials are read from `.env` (or Streamlit *secrets* when deployed – see `.streamlit/secrets.toml.example`); nothing is hard-coded.

## 5. Methodology followed
|---|---|
| Quality analysis | missing values, duplicates, PK uniqueness, wrong dtypes, business-rule violations, orphan FKs, IQR outliers → `reports/data_quality_report.csv` |
| Cleaning | dates → datetime; zip → 5-char text; text standardised; typo columns renamed; invalid prices/payments/timelines removed; missing product attributes imputed by category median; FK-safe filtering → `reports/cleaning_log.csv` |
| SQL | MySQL schema with PK/FK/CHECK constraints, load + verification, 13 analytical queries (joins, subqueries, CTEs, window functions) |
| Features | `order_features`, `customer_features`, `seller_features` tables (see below) |
| EDA | univariate, bivariate, multivariate, trend, correlation, distribution – 13+ saved figures |
| Statistics | Welch t-test, one-way ANOVA (+Welch/Kruskal/Tukey), chi-square (+Cramér's V) with assumption checks and effect sizes |
| Dashboard | 8-section Streamlit app with date/state filters, all data pulled live from SQL |

### Features that were engineered 
Total order value · delivery days · delivery delay (days vs estimate, date-level) · delayed flag · customer order count · customer total spending · average order value · repeat-customer indicator · recency · spend tier · seller revenue · seller order count · seller rating & delay rate · primary category / payment type per order.

### Key definitions
* **Valid sale:** status not `canceled`/`unavailable` and with ≥ 1 item. **Revenue** = item price + freight of valid sales.
* **Delayed:** delivered date (day) later than the estimated delivery date.

## 6. Statistical tests
| Test | Question | Method | Notes |
|---|---|---|---|
| T-test | Do delayed orders get lower reviews? | Welch independent t-test (one-sided) | Shapiro, Levene, Mann-Whitney check, Cohen's d, 95 % CI |
| ANOVA | Does order value differ by category? | One-way ANOVA on log(order value) | Levene, Welch ANOVA, Kruskal-Wallis, η², Tukey HSD |
| Chi-square | Is payment method associated with order status? | χ² test of independence | expected-count check, rare statuses merged, Cramér's V, residuals |

## 7. Dashboard sections
Business Overview · Sales Analysis · Customer Analysis · Seller & Product · Delivery Analysis · Customer Experience · Business Insights (auto-generated Observation → Interpretation → Impact) · SQL Showcase (runs the queries in `sql/analysis_queries.sql`).

## 8. Key findings & recommendations
*Fill this section with your own numbers after running the notebooks / dashboard (the Insights page and the notebook 06/07 summary cells give you the figures).*

| Observation | Interpretation | Recommendation |
|---|---|---|
| Delayed orders score __ vs __ stars | Delivery experience drives satisfaction | Carrier SLAs, realistic ETAs, proactive delay messages |
| Top 10 % of sellers = __ % of revenue | Seller concentration risk | Key-account management; develop mid-tier sellers |
| Only __ % of customers are repeat buyers | Weak retention | Post-delivery re-engagement, loyalty programme |
| Top states / categories = __ % of revenue | Concentrated demand | Focus logistics & stock; test growth regions/categories |
| Lowest-rated categories: __ | Quality / expectation gaps | Listing & quality audits |

