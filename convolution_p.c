#include <stdio.h>
#include <string.h>
#include <math.h>
#include <stdlib.h>
#include <omp.h>  // Añadimos la librería de OpenMP

// Estructura per emmagatzemar el contingut d'una imatge
struct imagenppm{
    int altura;
    int ancho;
    char *comentario;
    int maxcolor;
    int P;
    int *R;
    int *G;
    int *B;
};
typedef struct imagenppm* ImagenData;

// Estructura per emmagatzemar el contingut d'un kernel
struct structkernel{
    int kernelX;
    int kernelY;
    float *vkern;
};
typedef struct structkernel* kernelData;

//Functions Definition
ImagenData initimage(char* nombre, FILE **fp, int partitions, int halo);
ImagenData duplicateImageData(ImagenData src, int partitions, int halo);

int readImage(ImagenData Img, FILE **fp, int dim, int halosize, long int *position);
int duplicateImageChunk(ImagenData src, ImagenData dst, int dim);
int initfilestore(ImagenData img, FILE **fp, char* nombre, long *position);
int savingChunk(ImagenData img, FILE **fp, int dim, int offset);
int convolve2D(int* inbuf, int* outbuf, int sizeX, int sizeY, float* kernel, int ksizeX, int ksizeY);
void freeImagestructure(ImagenData *src);

//Open Image file and image struct initialization
ImagenData initimage(char* nombre, FILE **fp,int partitions, int halo){
    char c;
    char comentario[300];
    int i=0,chunk=0;
    ImagenData img=NULL;
    
    if ((*fp=fopen(nombre,"r"))==NULL){
        perror("Error: ");
    }
    else{
        img=(ImagenData) malloc(sizeof(struct imagenppm));
        fscanf(*fp,"%c%d ",&c,&(img->P));
        while((c=fgetc(*fp))!= '\n'){comentario[i]=c;i++;}
        comentario[i]='\0';
        img->comentario = calloc(strlen(comentario),sizeof(char));
        strcpy(img->comentario,comentario);
        fscanf(*fp,"%d %d %d",&img->ancho,&img->altura,&img->maxcolor);
        chunk = img->ancho*img->altura / partitions;
        chunk = chunk + img->ancho * halo;
        if ((img->R=calloc(chunk,sizeof(int))) == NULL) {return NULL;}
        if ((img->G=calloc(chunk,sizeof(int))) == NULL) {return NULL;}
        if ((img->B=calloc(chunk,sizeof(int))) == NULL) {return NULL;}
    }
    return img;
}

//Duplicate the Image struct for the resulting image
ImagenData duplicateImageData(ImagenData src, int partitions, int halo){
    int chunk=0;
    ImagenData dst=(ImagenData) malloc(sizeof(struct imagenppm));
    dst->P=src->P;
    dst->comentario = calloc(strlen(src->comentario),sizeof(char));
    strcpy(dst->comentario,src->comentario);
    dst->ancho=src->ancho;
    dst->altura=src->altura;
    dst->maxcolor=src->maxcolor;
    chunk = dst->ancho*dst->altura / partitions;
    chunk = chunk + src->ancho * halo;
    if ((dst->R=calloc(chunk,sizeof(int))) == NULL) {return NULL;}
    if ((dst->G=calloc(chunk,sizeof(int))) == NULL) {return NULL;}
    if ((dst->B=calloc(chunk,sizeof(int))) == NULL) {return NULL;}
    return dst;
}

//Read the corresponding chunk from the source Image
int readImage(ImagenData img, FILE **fp, int dim, int halosize, long *position){
    int i=0, k=0,haloposition=0;
    if (fseek(*fp,*position,SEEK_SET)) perror("Error: ");
    haloposition = dim-(img->ancho*halosize*2);
    for(i=0;i<dim;i++) {
        if (halosize != 0 && i == haloposition) *position=ftell(*fp);
        fscanf(*fp,"%d %d %d ",&img->R[i],&img->G[i],&img->B[i]);
        k++;
    }
    return 0;
}

//Duplication of the just readed source chunk to the destiny image struct chunk
int duplicateImageChunk(ImagenData src, ImagenData dst, int dim){
    int i=0;
    for(i=0;i<dim;i++){
        dst->R[i] = src->R[i];
        dst->G[i] = src->G[i];
        dst->B[i] = src->B[i];
    }
    return 0;
}

// Open kernel file and reading kernel matrix
kernelData leerKernel(char* nombre){
    FILE *fp;
    int i=0;
    kernelData kern=NULL;
    fp=fopen(nombre,"r");
    if(!fp){
        perror("Error: ");
    }
    else{
        kern=(kernelData) malloc(sizeof(struct structkernel));
        fscanf(fp,"%d,%d,", &kern->kernelX, &kern->kernelY);
        kern->vkern = (float *)malloc(kern->kernelX*kern->kernelY*sizeof(float));
        for (i=0;i<(kern->kernelX*kern->kernelY)-1;i++){
            fscanf(fp,"%f,",&kern->vkern[i]);
        }
        fscanf(fp,"%f",&kern->vkern[i]);
        fclose(fp);
    }
    return kern;
}

// Open the image file with the convolution results
int initfilestore(ImagenData img, FILE **fp, char* nombre, long *position){
    if ( (*fp=fopen(nombre,"w")) == NULL ){
        perror("Error: ");
        return -1;
    }
    fprintf(*fp,"P%d\n%s\n%d %d\n%d\n",img->P,img->comentario,img->ancho,img->altura,img->maxcolor);
    *position = ftell(*fp);
    return 0;
}

// Writing the image partition to the resulting file
int savingChunk(ImagenData img, FILE **fp, int dim, int offset){
    int i,k=0;
    for(i=offset;i<dim+offset;i++){
        fprintf(*fp,"%d %d %d ",img->R[i],img->G[i],img->B[i]);
        k++;
    }
    return 0;
}

void freeImagestructure(ImagenData *src){
    free((*src)->comentario);
    free((*src)->R);
    free((*src)->G);
    free((*src)->B);
    free(*src);
}


int convolve2D(int* in, int* out, int dataSizeX, int dataSizeY,
               float* kernel, int kernelSizeX, int kernelSizeY)
{
    int i;
    int kCenterX, kCenterY;
    
    // check validity of params
    if(!in || !out || !kernel) return -1;
    if(dataSizeX <= 0 || kernelSizeX <= 0) return -1;
    
    // find center position of kernel (half of kernel size)
    kCenterX = (int)kernelSizeX / 2;
    kCenterY = (int)kernelSizeY / 2;
    
    // START OPENMP PARALLEL REGION
    // We parallelize the outer loop. Variables inside are private to each thread.
    #pragma omp parallel for private(i)
    for(i= 0; i < dataSizeY; ++i)                   // number of rows
    {
        // compute the range of convolution, the current row of kernel should be between these
        int rowMax = i + kCenterY;
        int rowMin = i - dataSizeY + kCenterY;
        int j, m, n;
        
        for(j = 0; j < dataSizeX; ++j)              // number of columns
        {
            int colMax = j + kCenterX;
            int colMin = j - dataSizeX + kCenterX;
            float sum = 0;                          // temp accumulation buffer
            
            // Calculamos el puntero exacto e independiente para evitar data races
            int *inPtr = &in[dataSizeX * kCenterY + kCenterX + (i * dataSizeX) + j];
            int *outPtr = &out[(i * dataSizeX) + j];
            float *kPtr = kernel;

            for(m = 0; m < kernelSizeY; ++m)        // kernel rows
            {
                if(m <= rowMax && m > rowMin)
                {
                    for(n = 0; n < kernelSizeX; ++n)
                    {
                        if(n <= colMax && n > colMin)
                            sum += *(inPtr - n) * *kPtr;
                        
                        ++kPtr;
                    }
                }
                else
                    kPtr += kernelSizeX;
                
                inPtr -= dataSizeX;                 // move input data 1 raw up
            }
            
            // convert integer number
            if(sum >= 0) *outPtr = (int)(sum + 0.5f);
            else *outPtr = (int)(sum - 0.5f);
        }
    }
    
    return 0;
}

int main(int argc, char **argv)
{
    if(argc != 5)
    {
        printf("Usage: %s <image-file> <kernel-file> <result-file> <partitions>\n", argv[0]);
        return -1;
    }
    
    int imagesize, partitions, partsize, chunksize, halo, halosize;
    long position=0;
    double start, tstart=0, tend=0, tread=0, tcopy=0, tconv=0, tstore=0, treadk=0;
    FILE *fpsrc=NULL,*fpdst=NULL;
    ImagenData source=NULL, output=NULL;

    partitions = atoi(argv[4]);
    
    //Reading kernel matrix
    start = omp_get_wtime(); // Cambiado a wtime de OpenMP
    tstart = start;
    kernelData kern=NULL;
    if ( (kern = leerKernel(argv[2]))==NULL) return -1;
    
    if (partitions==1) halo=0;
    else halo = (kern->kernelY/2)*2;
    treadk = treadk + (omp_get_wtime() - start);

    //Reading Image Header
    start = omp_get_wtime();
    if ( (source = initimage(argv[1], &fpsrc, partitions, halo)) == NULL) return -1;
    tread = tread + (omp_get_wtime() - start);
    
    //Duplicate the image struct.
    start = omp_get_wtime();
    if ( (output = duplicateImageData(source, partitions, halo)) == NULL) return -1;
    tcopy = tcopy + (omp_get_wtime() - start);
    
    //Initialize Image Storing file.
    start = omp_get_wtime();
    if (initfilestore(output, &fpdst, argv[3], &position)!=0) return -1;
    tstore = tstore + (omp_get_wtime() - start);

    int c=0, offset=0;
    imagesize = source->altura*source->ancho;
    partsize  = (source->altura*source->ancho)/partitions;
    while (c < partitions) {
        start = omp_get_wtime();
        if (c==0) {
            halosize  = halo/2;
            chunksize = partsize + (source->ancho*halosize);
            offset   = 0;
        }
        else if(c<partitions-1) {
            halosize  = halo;
            chunksize = partsize + (source->ancho*halosize);
            offset    = (source->ancho*halo/2);
        }
        else {
            halosize  = halo/2;
            chunksize = partsize + (source->ancho*halosize);
            offset    = (source->ancho*halo/2);
        }
        
        if (readImage(source, &fpsrc, chunksize, halo/2, &position)) return -1;
        tread = tread + (omp_get_wtime() - start);
        
        //Duplicate the image chunk
        start = omp_get_wtime();
        if ( duplicateImageChunk(source, output, chunksize) ) return -1;
        tcopy = tcopy + (omp_get_wtime() - start);
        
        start = omp_get_wtime();
        
        convolve2D(source->R, output->R, source->ancho, (source->altura/partitions)+halosize, kern->vkern, kern->kernelX, kern->kernelY);
        convolve2D(source->G, output->G, source->ancho, (source->altura/partitions)+halosize, kern->vkern, kern->kernelX, kern->kernelY);
        convolve2D(source->B, output->B, source->ancho, (source->altura/partitions)+halosize, kern->vkern, kern->kernelX, kern->kernelY);
        
        tconv = tconv + (omp_get_wtime() - start);
        
        start = omp_get_wtime();
        if (savingChunk(output, &fpdst, partsize, offset)) return -1;
        tstore = tstore + (omp_get_wtime() - start);
        c++;
    }

    fclose(fpsrc);
    fclose(fpdst);
    
    tend = omp_get_wtime();
    
    printf("Imatge: %s\n", argv[1]);
    printf("ISizeX : %d\n", source->ancho);
    printf("ISizeY : %d\n", source->altura);
    printf("kSizeX : %d\n", kern->kernelX);
    printf("kSizeY : %d\n", kern->kernelY);
    printf("%.6lf seconds elapsed for Reading image file.\n", tread);
    printf("%.6lf seconds elapsed for copying image structure.\n", tcopy);
    printf("%.6lf seconds elapsed for Reading kernel matrix.\n", treadk);
    printf("%.6lf seconds elapsed for make the convolution.\n", tconv);
    printf("%.6lf seconds elapsed for writing the resulting image.\n", tstore);
    printf("%.6lf seconds elapsed\n", tend-tstart);
    
    freeImagestructure(&source);
    freeImagestructure(&output);
    
    return 0;
}