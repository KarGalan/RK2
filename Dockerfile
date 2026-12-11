FROM python:3.13-slim

WORKDIR /app

COPY requirements.txt .
RUN python -m pip install --no-cache-dir --upgrade pip \
    && python -m pip install --no-cache-dir \
       torch==2.15.0 \
       --index-url https://download.pytorch.org/whl/cpu \
    && python -m pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY monitoring ./monitoring
COPY mlops ./mlops
COPY outputs ./outputs

ENV APP_MODE=api
ENV PORT=8000
ENV MODEL_PATH=outputs/stage2_dcgan_generator.pt

EXPOSE 8000
EXPOSE 7860

CMD ["python", "-m", "app.launcher"]
