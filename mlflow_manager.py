#!/usr/bin/env python
"""
MLflow Experiment Manager
专业的 MLflow 实验管理工具

使用方法:
    python mlflow_manager.py list                    # 列出所有实验
    python mlflow_manager.py info <experiment_name>  # 查看实验详情
    python mlflow_manager.py delete <experiment_name> # 永久删除实验
    python mlflow_manager.py restore <experiment_name> # 恢复已删除的实验
"""

import sqlite3
import shutil
import os
import sys
from pathlib import Path
from datetime import datetime
from typing import Optional, List, Tuple


class MLflowManager:
    def __init__(self, db_path: str = "mlflow.db", artifacts_path: str = "artifacts"):
        self.db_path = db_path
        self.artifacts_path = artifacts_path
    
    def _connect(self):
        """建立数据库连接"""
        if not os.path.exists(self.db_path):
            print(f"✗ 数据库文件不存在: {self.db_path}")
            sys.exit(1)
        return sqlite3.connect(self.db_path)
    
    def list_experiments(self, show_deleted: bool = True):
        """列出所有实验"""
        conn = self._connect()
        cursor = conn.cursor()
        
        cursor.execute("""
            SELECT 
                experiment_id, 
                name, 
                lifecycle_stage,
                creation_time,
                last_update_time
            FROM experiments 
            ORDER BY experiment_id
        """)
        
        experiments = cursor.fetchall()
        
        print("\n" + "=" * 90)
        print("MLflow Experiments")
        print("=" * 90)
        print(f"{'ID':<5} {'Name':<35} {'Status':<12} {'Runs':<8} {'Created':<20}")
        print("-" * 90)
        
        for exp_id, name, stage, created, updated in experiments:
            if not show_deleted and stage == "deleted":
                continue
            
            # 获取运行数量
            cursor.execute("SELECT COUNT(*) FROM runs WHERE experiment_id = ?", (exp_id,))
            run_count = cursor.fetchone()[0]
            
            # 格式化时间
            created_str = datetime.fromtimestamp(created / 1000).strftime("%Y-%m-%d %H:%M")
            
            # 状态标记
            status_symbol = "✓" if stage == "active" else "✗"
            status_display = f"{status_symbol} {stage}"
            
            print(f"{exp_id:<5} {name:<35} {status_display:<12} {run_count:<8} {created_str:<20}")
        
        print("-" * 90)
        print(f"Total: {len(experiments)} experiments")
        print("=" * 90 + "\n")
        
        conn.close()
    
    def show_experiment_info(self, experiment_name: str):
        """显示实验详细信息"""
        conn = self._connect()
        cursor = conn.cursor()
        
        # 获取实验信息
        cursor.execute("""
            SELECT 
                experiment_id, 
                name, 
                artifact_location,
                lifecycle_stage,
                creation_time,
                last_update_time
            FROM experiments 
            WHERE name = ?
        """, (experiment_name,))
        
        result = cursor.fetchone()
        
        if not result:
            print(f"✗ Experiment '{experiment_name}' not found")
            conn.close()
            return
        
        exp_id, name, artifact_loc, stage, created, updated = result
        
        # 获取运行统计
        cursor.execute("""
            SELECT 
                COUNT(*) as total,
                SUM(CASE WHEN status = 'FINISHED' THEN 1 ELSE 0 END) as finished,
                SUM(CASE WHEN status = 'RUNNING' THEN 1 ELSE 0 END) as running,
                SUM(CASE WHEN status = 'FAILED' THEN 1 ELSE 0 END) as failed
            FROM runs 
            WHERE experiment_id = ?
        """, (exp_id,))
        
        stats = cursor.fetchone()
        total, finished, running, failed = stats
        
        # 获取最近的运行
        cursor.execute("""
            SELECT 
                run_uuid,
                run_name,
                start_time,
                end_time,
                status
            FROM runs 
            WHERE experiment_id = ?
            ORDER BY start_time DESC
            LIMIT 5
        """, (exp_id,))
        
        recent_runs = cursor.fetchall()
        
        # 打印信息
        print("\n" + "=" * 90)
        print(f"Experiment: {name}")
        print("=" * 90)
        print(f"ID:                {exp_id}")
        print(f"Status:            {'✓ Active' if stage == 'active' else '✗ Deleted'}")
        print(f"Artifact Location: {artifact_loc}")
        print(f"Created:           {datetime.fromtimestamp(created / 1000).strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"Last Updated:      {datetime.fromtimestamp(updated / 1000).strftime('%Y-%m-%d %H:%M:%S')}")
        
        print("\n" + "-" * 90)
        print("Run Statistics")
        print("-" * 90)
        print(f"Total Runs:        {total}")
        print(f"  ✓ Finished:      {finished}")
        print(f"  ⚡ Running:       {running}")
        print(f"  ✗ Failed:        {failed}")
        
        if recent_runs:
            print("\n" + "-" * 90)
            print("Recent Runs (Last 5)")
            print("-" * 90)
            print(f"{'Run ID':<36} {'Name':<25} {'Status':<12} {'Duration':<15}")
            print("-" * 90)
            
            for run_id, run_name, start, end, status in recent_runs:
                run_name = run_name or "Unnamed"
                status_symbol = {"FINISHED": "✓", "RUNNING": "⚡", "FAILED": "✗"}.get(status, "?")
                status_display = f"{status_symbol} {status}"
                
                if end and start:
                    duration = (end - start) / 1000  # 转换为秒
                    if duration < 60:
                        duration_str = f"{duration:.1f}s"
                    elif duration < 3600:
                        duration_str = f"{duration/60:.1f}min"
                    else:
                        duration_str = f"{duration/3600:.1f}h"
                else:
                    duration_str = "N/A"
                
                print(f"{run_id:<36} {run_name:<25} {status_display:<12} {duration_str:<15}")
        
        # 检查 artifacts 目录
        artifact_dir = Path(self.artifacts_path) / str(exp_id)
        if artifact_dir.exists():
            size = sum(f.stat().st_size for f in artifact_dir.rglob('*') if f.is_file())
            size_mb = size / (1024 * 1024)
            print(f"\nArtifacts Size:    {size_mb:.2f} MB")
        
        print("=" * 90 + "\n")
        
        conn.close()
    
    def delete_experiment(self, experiment_name: str, permanent: bool = True):
        """删除实验"""
        conn = self._connect()
        cursor = conn.cursor()
        
        # 获取实验信息
        cursor.execute("SELECT experiment_id, lifecycle_stage FROM experiments WHERE name = ?", 
                      (experiment_name,))
        result = cursor.fetchone()
        
        if not result:
            print(f"✗ Experiment '{experiment_name}' not found")
            conn.close()
            return
        
        experiment_id, stage = result
        
        if not permanent:
            # 软删除
            if stage == "deleted":
                print(f"⚠ Experiment '{experiment_name}' is already deleted")
                conn.close()
                return
            
            cursor.execute("UPDATE experiments SET lifecycle_stage = 'deleted' WHERE experiment_id = ?", 
                          (experiment_id,))
            cursor.execute("UPDATE runs SET lifecycle_stage = 'deleted' WHERE experiment_id = ?", 
                          (experiment_id,))
            conn.commit()
            print(f"✓ Experiment '{experiment_name}' marked as deleted (can be restored)")
        else:
            # 永久删除
            print(f"Permanently deleting experiment: {experiment_name} (ID: {experiment_id})")
            
            # 获取所有运行
            cursor.execute("SELECT run_uuid FROM runs WHERE experiment_id = ?", (experiment_id,))
            runs = cursor.fetchall()
            
            if runs:
                run_ids = [r[0] for r in runs]
                placeholders = ','.join(['?'] * len(run_ids))
                
                # 删除所有关联数据
                cursor.execute(f"DELETE FROM tags WHERE run_uuid IN ({placeholders})", run_ids)
                cursor.execute(f"DELETE FROM metrics WHERE run_uuid IN ({placeholders})", run_ids)
                cursor.execute(f"DELETE FROM params WHERE run_uuid IN ({placeholders})", run_ids)
                cursor.execute(f"DELETE FROM latest_metrics WHERE run_uuid IN ({placeholders})", run_ids)
                cursor.execute(f"DELETE FROM runs WHERE run_uuid IN ({placeholders})", run_ids)
                
                print(f"  Deleted {len(runs)} runs and associated data")
            
            # 删除实验
            cursor.execute("DELETE FROM experiments WHERE experiment_id = ?", (experiment_id,))
            
            # 删除 artifacts
            artifact_dir = Path(self.artifacts_path) / str(experiment_id)
            if artifact_dir.exists():
                shutil.rmtree(artifact_dir)
                print(f"  Deleted artifacts directory: {artifact_dir}")
            
            conn.commit()
            print(f"✓ Experiment '{experiment_name}' permanently deleted")
        
        conn.close()
    
    def restore_experiment(self, experiment_name: str):
        """恢复已删除的实验"""
        conn = self._connect()
        cursor = conn.cursor()
        
        # 获取实验信息
        cursor.execute("SELECT experiment_id, lifecycle_stage FROM experiments WHERE name = ?", 
                      (experiment_name,))
        result = cursor.fetchone()
        
        if not result:
            print(f"✗ Experiment '{experiment_name}' not found")
            conn.close()
            return
        
        experiment_id, stage = result
        
        if stage != "deleted":
            print(f"⚠ Experiment '{experiment_name}' is not deleted")
            conn.close()
            return
        
        # 恢复实验
        cursor.execute("UPDATE experiments SET lifecycle_stage = 'active' WHERE experiment_id = ?", 
                      (experiment_id,))
        cursor.execute("UPDATE runs SET lifecycle_stage = 'active' WHERE experiment_id = ?", 
                      (experiment_id,))
        
        conn.commit()
        print(f"✓ Experiment '{experiment_name}' restored successfully")
        
        conn.close()


def print_usage():
    """打印使用说明"""
    print("""
MLflow Experiment Manager
========================

Usage:
    python mlflow_manager.py <command> [arguments]

Commands:
    list                          List all experiments
    list --active                 List only active experiments
    
    info <experiment_name>        Show detailed experiment information
    
    delete <experiment_name>      Permanently delete experiment
    delete <experiment_name> --soft   Soft delete (can be restored)
    
    restore <experiment_name>     Restore a deleted experiment

Examples:
    python mlflow_manager.py list
    python mlflow_manager.py info GNN-HIV-Optuna
    python mlflow_manager.py delete GNN-HIV-Optuna
    python mlflow_manager.py restore GNN-HIV-Optuna
""")


def main():
    if len(sys.argv) < 2:
        print_usage()
        sys.exit(0)
    
    command = sys.argv[1].lower()
    manager = MLflowManager()
    
    if command == "list":
        show_deleted = "--active" not in sys.argv
        manager.list_experiments(show_deleted=show_deleted)
    
    elif command == "info":
        if len(sys.argv) < 3:
            print("✗ Please provide experiment name")
            print("Usage: python mlflow_manager.py info <experiment_name>")
            sys.exit(1)
        experiment_name = sys.argv[2]
        manager.show_experiment_info(experiment_name)
    
    elif command == "delete":
        if len(sys.argv) < 3:
            print("✗ Please provide experiment name")
            print("Usage: python mlflow_manager.py delete <experiment_name>")
            sys.exit(1)
        experiment_name = sys.argv[2]
        permanent = "--soft" not in sys.argv
        
        if permanent:
            confirm = input(f"⚠ Permanently delete '{experiment_name}'? This cannot be undone! (yes/no): ")
            if confirm.lower() != "yes":
                print("Cancelled")
                sys.exit(0)
        
        manager.delete_experiment(experiment_name, permanent=permanent)
    
    elif command == "restore":
        if len(sys.argv) < 3:
            print("✗ Please provide experiment name")
            print("Usage: python mlflow_manager.py restore <experiment_name>")
            sys.exit(1)
        experiment_name = sys.argv[2]
        manager.restore_experiment(experiment_name)
    
    else:
        print(f"✗ Unknown command: {command}")
        print_usage()
        sys.exit(1)


if __name__ == "__main__":
    main()

