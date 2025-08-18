# Railway Deployment Guide - Optimized for Speed

## 🚀 Quick Deploy to Railway

This application has been **aggressively optimized** for Railway deployment to prevent build timeouts.

### 🎯 Key Optimizations Made

1. **Minimal Dependencies**: Only essential packages with fixed versions
2. **Lazy Initialization**: Heavy ML components load only when needed
3. **Graceful Fallbacks**: Missing optional dependencies don't break the app
4. **Railway Startup Script**: Better error reporting and dependency checking
5. **Optimized Build Context**: `.dockerignore` excludes unnecessary files

### 📋 Prerequisites

1. **Railway Account**: Sign up at [railway.app](https://railway.app)
2. **Milvus Cloud**: Free tier at [milvus.io](https://milvus.io)
3. **Environment Variables**: Set these in Railway dashboard

### 🔧 Required Environment Variables

Set these in Railway dashboard → Variables tab:

```
MILVUS_URI=https://your-cluster.milvus.io
MILVUS_API_KEY=your-milvus-api-key
```

### 🚀 Deployment Steps

1. **Connect Repository**:
   - Go to Railway dashboard
   - Click "New Project" → "Deploy from GitHub repo"
   - Select your repository

2. **Set Environment Variables**:
   - In your Railway project, go to "Variables" tab
   - Add the required variables above

3. **Deploy**:
   - Railway will use the optimized `requirements.txt`
   - The `railway_start.py` script will handle startup
   - Application starts with lazy initialization

### 🔍 What Happens During Deployment

1. **Build Phase** (5-8 minutes):
   - Installs only essential dependencies
   - Skips heavy optional packages
   - Uses fixed versions for faster resolution

2. **Startup Phase** (30-60 seconds):
   - `railway_start.py` checks dependencies
   - Validates environment variables
   - Starts FastAPI with lazy initialization

3. **First Request** (when needed):
   - Vector database initializes on first use
   - Embedding model loads when required
   - No blocking during startup

### 🛠️ Troubleshooting

#### Build Timeout Issues

If you still get timeouts:

1. **Check Railway Logs**:
   - Look for specific package installation errors
   - Identify which dependency is causing delays

2. **Further Optimizations**:
   ```bash
   # Remove more optional dependencies from requirements.txt
   # Comment out these lines:
   # sentence-transformers==2.5.1
   # huggingface_hub==0.21.4
   ```

3. **Use Railway's Build Cache**:
   - Railway caches dependencies between builds
   - Subsequent deployments should be faster

#### Runtime Issues

1. **Missing Dependencies**:
   - Check Railway logs for import errors
   - Install missing packages via Railway shell or update requirements.txt

2. **Environment Variables**:
   - Verify all required variables are set
   - Check for typos in variable names

3. **Database Connections**:
   - Ensure Milvus Cloud is accessible
   - Check firewall settings

### 📊 Performance Expectations

- **Build Time**: 5-8 minutes (first time), 2-3 minutes (cached)
- **Startup Time**: 30-60 seconds
- **First Request**: 10-30 seconds (includes lazy initialization)
- **Subsequent Requests**: <1 second

### 🔄 Adding Optional Features Later

After successful deployment, you can add optional features:

```bash
# Install document processing
pip install python-docx pypdf pdfminer.six mammoth

# Install web scraping
pip install beautifulsoup4

# Install OpenAI integration
pip install openai
```

### 📞 Support

If you encounter issues:

1. Check Railway logs for specific error messages
2. Verify environment variables are correctly set
3. Ensure Milvus Cloud is accessible from Railway's servers
4. Consider using Railway's shell to debug interactively

### 🎉 Success Indicators

Your deployment is successful when you see:

```
🚀 Railway Graph RAG API Startup
==================================================
🔍 Checking dependencies...
✅ fastapi: Web framework
✅ uvicorn: ASGI server
✅ neo4j: Graph database
✅ pymilvus: Vector database
✅ sentence_transformers: ML embeddings
✅ huggingface_hub: Model hub
✅ grpcio: gRPC for Milvus
✅ jinja2: Template engine
✅ requests: HTTP client
✅ python-dotenv: Environment variables

🔧 Checking environment variables...
✅ MILVUS_URI: Milvus Cloud URI
✅ MILVUS_API_KEY: Milvus Cloud API key

✅ All checks passed! Starting application...
⏳ This may take a moment for lazy initialization...
INFO:     Uvicorn running on http://0.0.0.0:8003
```

Your application is now ready to handle requests! 🎯
