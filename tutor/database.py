"""Builds the small practice database every exercise runs against.

The data is fixed (no randomness), so every exercise always has the same
correct result. It is the same fictional retailer as in Excel Data Cleaner.
"""
import sqlite3

SCHEMA = """
CREATE TABLE customers (
    id      INTEGER PRIMARY KEY,
    name    TEXT NOT NULL,
    city    TEXT NOT NULL
);
CREATE TABLE products (
    id      INTEGER PRIMARY KEY,
    name    TEXT NOT NULL,
    price   REAL NOT NULL
);
CREATE TABLE orders (
    id          INTEGER PRIMARY KEY,
    customer_id INTEGER NOT NULL REFERENCES customers(id),
    order_date  TEXT NOT NULL
);
CREATE TABLE order_items (
    order_id    INTEGER NOT NULL REFERENCES orders(id),
    product_id  INTEGER NOT NULL REFERENCES products(id),
    quantity    INTEGER NOT NULL,
    PRIMARY KEY (order_id, product_id)
);
"""

CUSTOMERS = [
    (1, "Ana Smith", "New York"),
    (2, "Bob Jones", "Chicago"),
    (3, "Carla Diaz", "Houston"),
    (4, "David Lee", "Chicago"),
    (5, "Emma Brown", "San Francisco"),
    (6, "Frank Miller", "New York"),
    (7, "Grace Wilson", "Los Angeles"),
    (8, "Henry Taylor", "Houston"),
]

PRODUCTS = [
    (1, "Wireless Mouse", 24.99),
    (2, "Mechanical Keyboard", 89.50),
    (3, "USB-C Hub", 39.00),
    (4, "27-inch Monitor", 1249.00),
    (5, "Laptop Stand", 45.75),
    (6, "Webcam HD", 59.90),
    (7, "Noise Cancelling Headphones", 199.99),
]

ORDERS = [
    (101, 1, "2026-01-05"), (102, 2, "2026-01-07"), (103, 1, "2026-01-12"),
    (104, 3, "2026-01-20"), (105, 4, "2026-02-02"), (106, 2, "2026-02-03"),
    (107, 5, "2026-02-14"), (108, 1, "2026-02-21"), (109, 6, "2026-03-01"),
    (110, 2, "2026-03-09"), (111, 3, "2026-03-15"), (112, 4, "2026-03-28"),
]

ORDER_ITEMS = [
    (101, 1, 2), (101, 3, 1), (102, 4, 1), (103, 2, 1), (103, 1, 1),
    (104, 7, 1), (105, 5, 2), (105, 6, 1), (106, 3, 3), (107, 4, 2),
    (108, 7, 1), (108, 6, 1), (109, 2, 1), (110, 1, 5), (111, 5, 1),
    (112, 3, 1), (112, 7, 2),
]


def create_database(path=":memory:"):
    """Creates the practice database and returns an open connection."""
    conn = sqlite3.connect(path)
    conn.executescript(SCHEMA)
    conn.executemany("INSERT INTO customers VALUES (?, ?, ?)", CUSTOMERS)
    conn.executemany("INSERT INTO products VALUES (?, ?, ?)", PRODUCTS)
    conn.executemany("INSERT INTO orders VALUES (?, ?, ?)", ORDERS)
    conn.executemany("INSERT INTO order_items VALUES (?, ?, ?)", ORDER_ITEMS)
    conn.commit()
    return conn
