-- 元数据库（meta）：存自动采集 + 人工补充合并后的元数据，是事实源
CREATE DATABASE IF NOT EXISTS meta DEFAULT CHARACTER SET utf8mb4;
USE meta;

DROP TABLE IF EXISTS column_metric;
DROP TABLE IF EXISTS column_info;
DROP TABLE IF EXISTS metric_info;
DROP TABLE IF EXISTS table_info;

CREATE TABLE table_info (
  id          VARCHAR(64) PRIMARY KEY COMMENT '表唯一标识，格式 库名.表名',
  name        VARCHAR(64) NOT NULL COMMENT '真实表名',
  role        VARCHAR(16) NOT NULL COMMENT '表角色：dim/fact',
  description VARCHAR(512) NOT NULL COMMENT '表的业务含义说明'
) COMMENT='数仓表信息';

CREATE TABLE column_info (
  id          VARCHAR(128) PRIMARY KEY COMMENT '字段唯一标识，格式 库名.表名.字段名',
  name        VARCHAR(64) NOT NULL COMMENT '真实字段名',
  type        VARCHAR(64) NOT NULL COMMENT '字段数据类型',
  role        VARCHAR(32) NOT NULL COMMENT '字段角色：primary_key/foreign_key/dimension/measure',
  examples    JSON COMMENT '字段取值示例',
  description VARCHAR(512) NOT NULL COMMENT '字段的业务含义',
  alias       JSON COMMENT '字段同义词列表',
  sync        TINYINT(1) NOT NULL DEFAULT 0 COMMENT '取值是否同步到ES全文索引',
  table_id    VARCHAR(64) NOT NULL COMMENT '所属表标识',
  KEY idx_column_table (table_id)
) COMMENT='数仓字段信息';

CREATE TABLE metric_info (
  id               VARCHAR(64) PRIMARY KEY COMMENT '指标唯一标识',
  name             VARCHAR(64) NOT NULL COMMENT '指标名称，如 GMV、AOV',
  description      VARCHAR(512) NOT NULL COMMENT '指标业务含义',
  formula          VARCHAR(512) NOT NULL COMMENT '指标计算公式（结构化口径）',
  filter_condition VARCHAR(512) COMMENT '指标过滤条件，如订单状态=已支付',
  relevant_columns JSON COMMENT '指标相关字段列表，格式 表名.字段名',
  alias            JSON COMMENT '指标同义词列表'
) COMMENT='指标信息';

CREATE TABLE column_metric (
  column_id VARCHAR(128) NOT NULL COMMENT '字段标识',
  metric_id VARCHAR(64) NOT NULL COMMENT '指标标识',
  PRIMARY KEY (column_id, metric_id)
) COMMENT='字段与指标的关联关系';
