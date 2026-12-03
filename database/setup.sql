CREATE SCHEMA IF NOT EXISTS budget_tracker;
USE budget_tracker;

CREATE TABLE IF NOT EXISTS budgets (
    category VARCHAR(50) PRIMARY KEY,
    monthly_limit DECIMAL(10, 2) NOT NULL
);

CREATE TABLE IF NOT EXISTS transactions (
    id INT AUTO_INCREMENT PRIMARY KEY,
    amount DECIMAL(10, 2) NOT NULL,
    category VARCHAR(50) NOT NULL,
    merchant VARCHAR(100) NOT NULL,
    description TEXT,
    transaction_date DATE NOT NULL,
    embedding JSON,
    chroma_indexed BOOLEAN NOT NULL DEFAULT FALSE,
    INDEX idx_category_date (category, transaction_date),
    FOREIGN KEY (category) REFERENCES budgets(category)
);
