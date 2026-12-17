-- 掌柜问数数仓（dw）：星型模型，DDL 带注释，注释是元数据自动采集的第一来源
CREATE DATABASE IF NOT EXISTS dw DEFAULT CHARACTER SET utf8mb4;
USE dw;

DROP TABLE IF EXISTS fact_order;
DROP TABLE IF EXISTS dim_region;
DROP TABLE IF EXISTS dim_customer;
DROP TABLE IF EXISTS dim_product;
DROP TABLE IF EXISTS dim_date;

CREATE TABLE dim_region (
  region_id   INT PRIMARY KEY COMMENT '地区唯一标识',
  province    VARCHAR(32) NOT NULL COMMENT '订单所属的省份名称',
  region_name VARCHAR(32) NOT NULL COMMENT '订单所属的大区名称，如华东、华南',
  country     VARCHAR(32) NOT NULL COMMENT '地区所属国家名称'
) COMMENT='地区维度表，用于描述订单发生的地理区域信息';

CREATE TABLE dim_customer (
  customer_id   INT PRIMARY KEY COMMENT '客户唯一标识',
  customer_name VARCHAR(64) NOT NULL COMMENT '客户名称',
  gender        VARCHAR(8)  NOT NULL COMMENT '客户性别',
  member_level  VARCHAR(16) NOT NULL COMMENT '客户会员等级'
) COMMENT='客户维度表，描述下单客户的基本属性';

CREATE TABLE dim_product (
  product_id   INT PRIMARY KEY COMMENT '商品唯一标识',
  product_name VARCHAR(128) NOT NULL COMMENT '商品名称',
  category     VARCHAR(32)  NOT NULL COMMENT '商品所属品类',
  brand        VARCHAR(64)  NOT NULL COMMENT '商品品牌名称'
) COMMENT='商品维度表，描述商品的基本属性信息';

CREATE TABLE dim_date (
  date_id INT PRIMARY KEY COMMENT '日期唯一标识，格式 yyyyMMdd',
  year    INT NOT NULL COMMENT '年份',
  quarter INT NOT NULL COMMENT '季度，1-4',
  month   INT NOT NULL COMMENT '月份，1-12',
  day     INT NOT NULL COMMENT '日，1-31'
) COMMENT='时间维度表，用于多时间粒度分析';

CREATE TABLE fact_order (
  order_id       BIGINT PRIMARY KEY COMMENT '订单唯一标识',
  customer_id    INT NOT NULL COMMENT '关联客户维度的外键',
  product_id     INT NOT NULL COMMENT '关联商品维度的外键',
  date_id        INT NOT NULL COMMENT '关联时间维度的外键，格式 yyyyMMdd',
  region_id      INT NOT NULL COMMENT '关联地区维度的外键',
  order_quantity INT NOT NULL COMMENT '订单中商品的购买数量',
  order_amount   DECIMAL(12,2) NOT NULL COMMENT '订单金额，用户实付金额',
  order_status   VARCHAR(16) NOT NULL COMMENT '订单状态：已支付/已取消/已退款',
  KEY idx_fact_date (date_id),
  KEY idx_fact_region (region_id),
  KEY idx_fact_product (product_id),
  KEY idx_fact_customer (customer_id)
) COMMENT='订单事实表，记录订单数量和金额等核心指标';
