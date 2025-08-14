import mlflow
import dagshub

mlflow.set_tracking_url('https://dagshub.com/parthgiht/MLOPs-mini-project.mlflow')
dagshub.init(repo_owner='parthgiht', repo_name='MLOPs-mini-project', mlflow=True)


with mlflow.start_run():
  mlflow.log_param('parameter name', 'value')
  mlflow.log_metric('metric name', 1)
