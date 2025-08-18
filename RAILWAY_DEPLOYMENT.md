# Railway Deployment Guide

## Quick Deploy to Railway

This application has been optimized for Railway deployment with the following improvements:

### 🚀 Optimizations Made

1. **Lazy Initialization**: Vector database (Milvus) is now initialized only when first needed, preventing startup timeouts
2. **Fast Startup**: Application starts quickly and serves requests immediately
3. **Optimized Dependencies**: Fixed versions for faster installation
4. **Railway Configuration**: Added `railway.json` for optimal deployment settings

### 📋 Prerequisites

1. **Railway Account**: Sign up at [railway.app](https://railway.app)
2. **Environment Variables**: Set these in Railway dashboard:
   - `MILVUS_URI`: Your Milvus Cloud URI
   - `MILVUS_API_KEY`: Your Milvus Cloud API key
   - `NEO4J_URI`: Your Neo4j database URI (optional)
   - `NEO4J_USER`: Neo4j username (optional)
   - `NEO4J_PASSWORD`: Neo4j password (optional)
   - `OPENAI_API_KEY`: OpenAI API key (optional)

### 🚀 Deployment Steps

1. **Connect Repository**:
   - Go to Railway dashboard
   - Click "New Project" → "Deploy from GitHub repo"
   - Select your repository

2. **Set Environment Variables**:
   - In your Railway project, go to "Variables" tab
   - Add all required environment variables listed above

3. **Deploy**:
   - Railway will automatically detect the Python project
   - Build will use the optimized `requirements.txt`
   - Application will start with lazy initialization

### ⚡ What Happens During Deployment

1. **Fast Build**: Dependencies install quickly with fixed versions
2. **Quick Startup**: Application starts in ~10-30 seconds
3. **Lazy Loading**: Vector database initializes only when first chat request is made
4. **Health Check**: Railway monitors `/api/graph/health` endpoint

### 🔧 Troubleshooting

**Build Timeout**: 
- The application now starts quickly without heavy ML initialization
- Vector database loads on first use

**Environment Variables**:
- Make sure all required variables are set in Railway dashboard
- Check logs for missing variable warnings

**Health Check**:
- Application responds to health checks immediately
- Vector database status is reported but doesn't block startup

### 📊 Performance

- **Startup Time**: ~10-30 seconds (vs 2-5 minutes before)
- **First Request**: May take 30-60 seconds to initialize vector database
- **Subsequent Requests**: Fast response times

### 🎯 Key Benefits

✅ **No More Build Timeouts**: Lazy initialization prevents Railway timeouts
✅ **Fast Deployment**: Optimized dependencies and configuration
✅ **Full Functionality**: All features work as before
✅ **Scalable**: Railway can handle traffic spikes automatically
