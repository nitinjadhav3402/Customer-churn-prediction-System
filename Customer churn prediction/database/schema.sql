-- ============================================================================
-- Customer Churn Prediction & Retention Analytics System - MySQL Schema
-- ============================================================================
-- Compatible with MySQL 8.0+
-- Run this script once on your MySQL server, or initialize via the Settings page.

CREATE DATABASE IF NOT EXISTS customer_churn_db
    CHARACTER SET utf8mb4
    COLLATE utf8mb4_unicode_ci;

USE customer_churn_db;

-- 1. Customers Table
CREATE TABLE IF NOT EXISTS customers (
    id BIGINT AUTO_INCREMENT PRIMARY KEY,
    customer_code VARCHAR(64) NOT NULL UNIQUE,
    gender VARCHAR(20) NULL,
    senior_citizen TINYINT(1) NOT NULL DEFAULT 0,
    partner VARCHAR(10) NULL,
    dependents VARCHAR(10) NULL,
    tenure INT NOT NULL DEFAULT 0,
    phone_service VARCHAR(20) NULL,
    multiple_lines VARCHAR(30) NULL,
    internet_service VARCHAR(30) NULL,
    online_security VARCHAR(30) NULL,
    online_backup VARCHAR(30) NULL,
    device_protection VARCHAR(30) NULL,
    tech_support VARCHAR(30) NULL,
    streaming_tv VARCHAR(30) NULL,
    streaming_movies VARCHAR(30) NULL,
    contract VARCHAR(30) NULL,
    paperless_billing VARCHAR(10) NULL,
    payment_method VARCHAR(50) NULL,
    monthly_charges DECIMAL(10, 2) NOT NULL DEFAULT 0.00,
    total_charges DECIMAL(12, 2) NOT NULL DEFAULT 0.00,
    actual_churn VARCHAR(10) NULL,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    INDEX idx_customers_contract (contract),
    INDEX idx_customers_tenure (tenure),
    INDEX idx_customers_payment (payment_method)
) ENGINE=InnoDB;

-- 2. Model Information Table
CREATE TABLE IF NOT EXISTS model_info (
    id BIGINT AUTO_INCREMENT PRIMARY KEY,
    model_version VARCHAR(64) NOT NULL UNIQUE,
    model_name VARCHAR(100) NOT NULL,
    algorithm VARCHAR(100) NOT NULL,
    imbalance_strategy VARCHAR(50) NOT NULL DEFAULT 'none',
    accuracy DECIMAL(6, 4) NULL,
    precision_score DECIMAL(6, 4) NULL,
    recall_score DECIMAL(6, 4) NULL,
    f1_score DECIMAL(6, 4) NULL,
    roc_auc DECIMAL(6, 4) NULL,
    feature_count INT NOT NULL DEFAULT 0,
    training_rows INT NOT NULL DEFAULT 0,
    artifact_path VARCHAR(255) NULL,
    config_json JSON NULL,
    is_active TINYINT(1) NOT NULL DEFAULT 0,
    trained_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    INDEX idx_model_active (is_active),
    INDEX idx_model_name (model_name)
) ENGINE=InnoDB;

-- 3. Prediction History (Batch / Session Audit Log)
CREATE TABLE IF NOT EXISTS prediction_history (
    id BIGINT AUTO_INCREMENT PRIMARY KEY,
    batch_id VARCHAR(64) NOT NULL UNIQUE,
    prediction_mode ENUM('individual', 'bulk') NOT NULL DEFAULT 'individual',
    model_version VARCHAR(64) NOT NULL,
    total_records INT NOT NULL DEFAULT 1,
    high_risk_count INT NOT NULL DEFAULT 0,
    medium_risk_count INT NOT NULL DEFAULT 0,
    low_risk_count INT NOT NULL DEFAULT 0,
    predicted_churn_count INT NOT NULL DEFAULT 0,
    source_filename VARCHAR(255) NULL,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    INDEX idx_history_mode (prediction_mode),
    INDEX idx_history_created (created_at),
    CONSTRAINT fk_history_model
        FOREIGN KEY (model_version) REFERENCES model_info(model_version)
        ON UPDATE CASCADE
        ON DELETE RESTRICT
) ENGINE=InnoDB;

-- 4. Prediction Results (Customer-level Predictions)
CREATE TABLE IF NOT EXISTS prediction_results (
    id BIGINT AUTO_INCREMENT PRIMARY KEY,
    history_id BIGINT NOT NULL,
    customer_id BIGINT NULL,
    customer_code VARCHAR(64) NULL,
    predicted_churn TINYINT(1) NOT NULL,
    predicted_label VARCHAR(10) NOT NULL,
    churn_probability DECIMAL(6, 4) NOT NULL,
    risk_category ENUM('Low Risk', 'Medium Risk', 'High Risk') NOT NULL,
    top_factors_json JSON NULL,
    recommended_action VARCHAR(255) NULL,
    recommendation_priority VARCHAR(30) NULL,
    model_version VARCHAR(64) NOT NULL,
    predicted_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    INDEX idx_results_risk (risk_category),
    INDEX idx_results_prob (churn_probability),
    INDEX idx_results_customer_code (customer_code),
    INDEX idx_results_predicted_at (predicted_at),
    CONSTRAINT fk_results_history
        FOREIGN KEY (history_id) REFERENCES prediction_history(id)
        ON DELETE CASCADE,
    CONSTRAINT fk_results_customer
        FOREIGN KEY (customer_id) REFERENCES customers(id)
        ON DELETE SET NULL
) ENGINE=InnoDB;
