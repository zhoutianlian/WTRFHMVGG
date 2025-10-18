-- PostgreSQL role provisioning for the FHMV analytics database.
-- --------------------------------------------------------------
-- Run this script as a superuser or database owner. It is safe to execute
-- multiple times; each block checks for existing roles before creating them.

\set ON_ERROR_STOP on

-- Create roles when missing -------------------------------------------------
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'db_admin') THEN
        CREATE ROLE db_admin WITH LOGIN CREATEDB CREATEROLE;
    END IF;
END$$;

DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'quant_researcher') THEN
        CREATE ROLE quant_researcher WITH LOGIN;
    END IF;
END$$;

DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'data_ingestor') THEN
        CREATE ROLE data_ingestor WITH LOGIN;
    END IF;
END$$;

-- Grant privileges ----------------------------------------------------------
GRANT ALL PRIVILEGES ON DATABASE current_database() TO db_admin;
GRANT ALL PRIVILEGES ON ALL TABLES IN SCHEMA public TO db_admin;
GRANT ALL PRIVILEGES ON ALL SEQUENCES IN SCHEMA public TO db_admin;
ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT ALL PRIVILEGES ON TABLES TO db_admin;
ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT ALL PRIVILEGES ON SEQUENCES TO db_admin;

GRANT CONNECT ON DATABASE current_database() TO quant_researcher;
GRANT USAGE ON SCHEMA public TO quant_researcher;
GRANT SELECT ON ALL TABLES IN SCHEMA public TO quant_researcher;
ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT SELECT ON TABLES TO quant_researcher;

GRANT CONNECT ON DATABASE current_database() TO data_ingestor;
GRANT USAGE ON SCHEMA public TO data_ingestor;
GRANT INSERT, UPDATE ON ALL TABLES IN SCHEMA public TO data_ingestor;
ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT INSERT, UPDATE ON TABLES TO data_ingestor;
REVOKE DELETE ON ALL TABLES IN SCHEMA public FROM data_ingestor;
ALTER DEFAULT PRIVILEGES IN SCHEMA public REVOKE DELETE ON TABLES FROM data_ingestor;

-- Optional convenience grants for researchers to inspect views/materialised data
GRANT SELECT ON ALL SEQUENCES IN SCHEMA public TO quant_researcher;
ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT SELECT ON SEQUENCES TO quant_researcher;
