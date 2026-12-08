# Model training notebooks

Training workflows are maintained in Google Colab and are not part of the
application runtime:

- [Whisper distress fine-tuning notebook](https://colab.research.google.com/drive/1HQ9Cr7nTkKCvrY_yOJ0d7nFV00PycG0W)
- [ResNet-50 fire severity fine-tuning notebook](https://colab.research.google.com/drive/1OedeLuNTo15256h8KW0qQSdJv8JfNmqL)
- [XGBoost fire-priority training notebook](https://colab.research.google.com/drive/1oOmRDSKcglagsh9rD20LnsCLlyB4C6yi)

The application loads the trained model artifacts from the corresponding
`fine_tuned_config` directories.
