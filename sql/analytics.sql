
CREATE SCHEMA IF NOT EXISTS analytics;


-- 1. Enriched daily sales

CREATE OR REPLACE VIEW analytics.v_daily_sales AS
SELECT
    s.store_id,
    st.city_id,
    s.product_id,
    p.management_group_id,
    p.first_category_id,
    p.second_category_id,
    p.third_category_id,
    s.date,
    d.year,
    d.month,
    d.quarter,
    d.weekday,
    d.holiday_flag,
    s.sale_amount,
    s.stockout_hours,
    s.discount,
    s.activity_flag,
    CASE
        WHEN s.stockout_hours > 0 THEN 1
        ELSE 0
    END AS stockout_flag,
    (16.0 - s.stockout_hours) / 16.0
        AS availability_rate,
    w.precipitation,
    w.avg_temperature,
    w.avg_humidity,
    w.avg_wind_level
FROM warehouse.fact_daily_sales s
JOIN warehouse.dim_store st
    ON s.store_id = st.store_id
JOIN warehouse.dim_product p
    ON s.product_id = p.product_id
JOIN warehouse.dim_date d
    ON s.date = d.date
LEFT JOIN warehouse.fact_daily_weather w
    ON s.store_id = w.store_id
    AND s.date = w.date;


-- 2. Daily operational KPIs

CREATE OR REPLACE VIEW analytics.v_daily_kpis AS
SELECT
    date,
    COUNT(*) AS observations,
    COUNT(DISTINCT store_id) AS active_stores,
    COUNT(DISTINCT product_id) AS active_products,
    SUM(sale_amount) AS total_sales,
    AVG(sale_amount) AS avg_sales,
    SUM(stockout_hours) AS total_stockout_hours,
    AVG(stockout_flag) * 100 AS stockout_rate_pct,
    AVG(availability_rate) * 100
        AS availability_rate_pct
FROM analytics.v_daily_sales
GROUP BY date;


-- 3. Store performance

CREATE OR REPLACE VIEW analytics.v_store_performance AS
SELECT
    store_id,
    city_id,
    COUNT(*) AS observations,
    COUNT(DISTINCT product_id) AS product_count,
    COUNT(DISTINCT date) AS observed_days,
    SUM(sale_amount) AS total_sales,
    AVG(sale_amount) AS avg_sales,
    SUM(stockout_hours) AS total_stockout_hours,
    AVG(stockout_flag) * 100 AS stockout_rate_pct,
    AVG(availability_rate) * 100
        AS availability_rate_pct
FROM analytics.v_daily_sales
GROUP BY store_id, city_id;


-- 4. Product performance

CREATE OR REPLACE VIEW analytics.v_product_performance AS
SELECT
    product_id,
    first_category_id,
    second_category_id,
    third_category_id,
    COUNT(*) AS observations,
    COUNT(DISTINCT store_id) AS store_count,
    SUM(sale_amount) AS total_sales,
    AVG(sale_amount) AS avg_sales,
    STDDEV_POP(sale_amount) AS sales_std,
    STDDEV_POP(sale_amount)
        / NULLIF(AVG(sale_amount), 0)
        AS coefficient_of_variation,
    AVG(stockout_flag) * 100 AS stockout_rate_pct,
    AVG(availability_rate) * 100
        AS availability_rate_pct
FROM analytics.v_daily_sales
GROUP BY
    product_id,
    first_category_id,
    second_category_id,
    third_category_id;


-- 5. Store-product inventory risk indicators

CREATE OR REPLACE VIEW analytics.v_inventory_risk AS
SELECT
    store_id,
    product_id,
    COUNT(*) AS observed_days,
    AVG(sale_amount) AS avg_daily_sales,
    STDDEV_POP(sale_amount) AS sales_std,
    SUM(stockout_flag) AS stockout_days,
    AVG(stockout_flag) * 100 AS stockout_rate_pct,
    AVG(stockout_hours) AS avg_stockout_hours,
    AVG(availability_rate) * 100
        AS availability_rate_pct,
    MAX(date) AS last_observed_date
FROM analytics.v_daily_sales
GROUP BY store_id, product_id;


-- 6. Weekly sales patterns

CREATE OR REPLACE VIEW analytics.v_weekday_patterns AS
SELECT
    weekday,
    holiday_flag,
    COUNT(*) AS observations,
    AVG(sale_amount) AS avg_sales,
    AVG(stockout_flag) * 100 AS stockout_rate_pct,
    AVG(availability_rate) * 100
        AS availability_rate_pct
FROM analytics.v_daily_sales
GROUP BY weekday, holiday_flag;


-- 7. Promotion performance

CREATE OR REPLACE VIEW analytics.v_promotion_performance AS
SELECT
    product_id,
    activity_flag,
    COUNT(*) AS observations,
    AVG(discount) AS avg_discount_factor,
    AVG(sale_amount) AS avg_sales,
    AVG(stockout_flag) * 100 AS stockout_rate_pct,
    AVG(availability_rate) * 100
        AS availability_rate_pct
FROM analytics.v_daily_sales
GROUP BY product_id, activity_flag;


-- 8. Monthly performance

CREATE OR REPLACE VIEW analytics.v_monthly_performance AS
SELECT
    DATE_TRUNC('month', date)::DATE AS month,
    COUNT(*) AS observations,
    COUNT(DISTINCT date) AS observed_days,
    SUM(sale_amount) AS total_sales,
    AVG(sale_amount) AS avg_sales,
    SUM(stockout_hours) AS total_stockout_hours,
    AVG(stockout_flag) * 100 AS stockout_rate_pct,
    AVG(availability_rate) * 100
        AS availability_rate_pct
FROM analytics.v_daily_sales
GROUP BY DATE_TRUNC('month', date)::DATE;
