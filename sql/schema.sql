CREATE SCHEMA IF NOT EXISTS warehouse;

CREATE TABLE IF NOT EXISTS warehouse.dim_store (
    store_id INTEGER PRIMARY KEY,
    city_id INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS warehouse.dim_product (
    product_id INTEGER PRIMARY KEY,
    management_group_id INTEGER NOT NULL,
    first_category_id INTEGER NOT NULL,
    second_category_id INTEGER NOT NULL,
    third_category_id INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS warehouse.dim_date (
    date DATE PRIMARY KEY,
    year SMALLINT NOT NULL,
    month SMALLINT NOT NULL CHECK (month BETWEEN 1 AND 12),
    quarter SMALLINT NOT NULL CHECK (quarter BETWEEN 1 AND 4),
    weekday SMALLINT NOT NULL CHECK (weekday BETWEEN 1 AND 7),
    holiday_flag BOOLEAN NOT NULL
);

CREATE TABLE IF NOT EXISTS warehouse.fact_daily_sales (
    store_id INTEGER NOT NULL,
    product_id INTEGER NOT NULL,
    date DATE NOT NULL,
    sale_amount DOUBLE PRECISION NOT NULL CHECK (sale_amount >= 0),
    stockout_hours SMALLINT NOT NULL CHECK (stockout_hours BETWEEN 0 AND 16),
    discount DOUBLE PRECISION NOT NULL CHECK (discount BETWEEN 0 AND 1),
    activity_flag BOOLEAN NOT NULL,

    PRIMARY KEY (store_id, product_id, date),

    FOREIGN KEY (store_id) REFERENCES warehouse.dim_store(store_id),
    FOREIGN KEY (product_id) REFERENCES warehouse.dim_product(product_id),
    FOREIGN KEY (date) REFERENCES warehouse.dim_date(date)
);

CREATE TABLE IF NOT EXISTS warehouse.fact_daily_weather (
    store_id INTEGER NOT NULL,
    date DATE NOT NULL,
    precipitation DOUBLE PRECISION NOT NULL CHECK (precipitation >= 0),
    avg_temperature DOUBLE PRECISION NOT NULL,
    avg_humidity DOUBLE PRECISION NOT NULL,
    avg_wind_level DOUBLE PRECISION NOT NULL CHECK (avg_wind_level >= 0),

    PRIMARY KEY (store_id, date),

    FOREIGN KEY (store_id) REFERENCES warehouse.dim_store(store_id),
    FOREIGN KEY (date) REFERENCES warehouse.dim_date(date)
);